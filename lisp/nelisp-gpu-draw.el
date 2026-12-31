;;; nelisp-gpu-draw.el --- triangles on the GPU server  -*- lexical-binding: t; -*-

;; SPDX-License-Identifier: GPL-3.0-or-later

;; Images, samplers, graphics pipelines and draw batches of host/vkserver.c
;; (opcodes 20 to 29; the protocol comment there is the reference).
;; Shader modules are unibyte strings of SPIR-V.  Every refusal by the server
;; is signalled as an error.

;;; Code:

(require 'cl-lib)
(require 'nelisp-gpu-server)
(require 'nelisp-gpu-spirv)

(cl-defstruct (nelisp-gpu-draw-image (:constructor nelisp-gpu-draw--image-make)
                                     (:copier nil))
  handle width height format samples)

(defconst nelisp-gpu-draw--none #xffffffff)

(defvar nelisp-gpu-draw--readback nil
  "Cons of the server process and (WORDS . HANDLE) of the read-back buffer.")
(defvar nelisp-gpu-draw--clear-cache nil
  "Alist of (SERVER . KEY) to the pipeline used for masked clears.")

;;;; Requests

(defun nelisp-gpu-draw--u (&rest ns)
  "Encode the integers NS as little-endian words."
  ;; A batch calls this some ten times per draw: fill one string.
  (let ((s (make-string (* 4 (length ns)) 0))
        (i 0))
    (while ns
      (let ((n (car ns)))
        (aset s i (logand n 255))
        (aset s (+ i 1) (logand (ash n -8) 255))
        (aset s (+ i 2) (logand (ash n -16) 255))
        (aset s (+ i 3) (logand (ash n -24) 255)))
      (setq ns (cdr ns) i (+ i 4)))
    s))

(defvar nelisp-gpu-draw--floats (make-hash-table :test 'equal)
  "List of numbers to its encoding; draws repeat the same few.")

(defun nelisp-gpu-draw--f (&rest xs)
  "Encode the numbers XS as 32-bit floats."
  (or (gethash xs nelisp-gpu-draw--floats)
      (progn
        (when (> (hash-table-count nelisp-gpu-draw--floats) 4096)
          (clrhash nelisp-gpu-draw--floats))
        (puthash (copy-sequence xs)
                 (nelisp-gpu--floats-bytes
                  (list (apply #'vector (mapcar #'float xs))))
                 nelisp-gpu-draw--floats))))

(defun nelisp-gpu-draw--blob (bytes)
  (concat bytes (make-string (% (- 4 (% (length bytes) 4)) 4) 0)))

(defun nelisp-gpu-draw--call (op payload &optional creates)
  "Send OP with PAYLOAD; return the new handle when CREATES is non-nil."
  (unless (nelisp-gpu-server-up-p) (nelisp-gpu-server-start))
  (let* ((head
          (if (<= (length payload) 2048)
              (concat (nelisp-gpu-draw--u op (length payload)) payload)
            ;; The pipe is slow, and a private file is not.
            (let ((path (nelisp-gpu-server-shm-file "draw"))
                  (coding-system-for-write 'binary))
              (write-region payload nil path nil 'silent)
              (set-file-modes path #o600)
              (let ((name (encode-coding-string path 'utf-8 t)))
                (concat (nelisp-gpu-draw--u op (logior #x80000000 (length name)))
                        name)))))
         (reply (nelisp-gpu--server-xfer head (if creates 8 4))))
    (unless (zerop (nelisp-gpu--u32-at reply 0))
      (error "vkserver refused drawing request %d" op))
    (and creates (nelisp-gpu--u32-at reply 4))))

;;;; Images

(cl-defun nelisp-gpu-draw-image (width height &key (kind 'target) (format 'rgba8)
                                       (levels 1) (samples 1) cube)
  "Create an image.  KIND is `target', `depth' (with stencil) or `texture'.
FORMAT is `rgba8', `rgba32f' or, for a texture, `srgba8'."
  (let ((f (pcase format ('rgba8 0) ('rgba32f 1) ('srgba8 2)
              (_ (error "Bad format")))))
    (nelisp-gpu-draw--image-make
     :width width :height height :format f :samples samples
     :handle (nelisp-gpu-draw--call
              20 (nelisp-gpu-draw--u
                  (pcase kind ('target 0) ('depth 1) ('texture 2)
                         (_ (error "Bad kind")))
                  f width height levels samples (if cube 1 0))
              t))))

(cl-defun nelisp-gpu-draw-write (image bytes x y width height &key (level 0) (face 0))
  "Upload BYTES, rows from the top, to a rectangle of IMAGE."
  (when (multibyte-string-p bytes)
    (error "nelisp-gpu-draw: BYTES must be a unibyte string"))
  (nelisp-gpu-draw--call
   21 (concat (nelisp-gpu-draw--u (nelisp-gpu-draw-image-handle image) level face
                                  x y width height (length bytes))
              (nelisp-gpu-draw--blob bytes))))

(cl-defun nelisp-gpu-draw-copy (image buffer &key (x 0) (y 0) width height
                                      (offset 0) argb (level 0) (face 0))
  "Copy a rectangle of IMAGE into the resident BUFFER at word OFFSET.
With ARGB the words are ARGB32 (bytes B G R A), ready for display."
  (nelisp-gpu-draw--call
   22 (nelisp-gpu-draw--u
       (nelisp-gpu-draw-image-handle image) level face x y
       (or width (max 1 (ash (nelisp-gpu-draw-image-width image) (- level))))
       (or height (max 1 (ash (nelisp-gpu-draw-image-height image) (- level))))
       buffer offset (if argb 1 0))))

(defun nelisp-gpu-draw--readback-buffer (words)
  "The resident buffer for reading back, of at least WORDS words."
  (unless (and (eq (car nelisp-gpu-draw--readback) nelisp-gpu--server-proc)
               (>= (cadr nelisp-gpu-draw--readback) words))
    (when (eq (car nelisp-gpu-draw--readback) nelisp-gpu--server-proc)
      (nelisp-gpu-server-free (cddr nelisp-gpu-draw--readback)))
    (setq nelisp-gpu-draw--readback
          (cons nelisp-gpu--server-proc
                (cons words (nelisp-gpu-server-alloc words)))))
  (cddr nelisp-gpu-draw--readback))

(cl-defun nelisp-gpu-draw-read (image &key (x 0) (y 0) width height argb
                                      (level 0) (face 0))
  "Return the bytes of a rectangle of IMAGE, rows from the top."
  (unless (nelisp-gpu-server-up-p) (nelisp-gpu-server-start))
  (let* ((w (or width (max 1 (ash (nelisp-gpu-draw-image-width image) (- level)))))
         (h (or height (max 1 (ash (nelisp-gpu-draw-image-height image) (- level)))))
         (words (* w h (if (and (= 1 (nelisp-gpu-draw-image-format image))
                                (not argb))
                           4 1))))
    (let ((buffer (nelisp-gpu-draw--readback-buffer words)))
      (nelisp-gpu-draw-copy image buffer :x x :y y :width w :height h
                            :argb argb :level level :face face)
      (nelisp-gpu-server-read-file buffer 0 words))))

(cl-defun nelisp-gpu-draw-read-frame (image &key flip)
  "Level 0 of IMAGE as B G R A bytes, see `nelisp-gpu-server-read-frame'.
Return (BYTES . OPAQUE); with FLIP the bottom row comes first in IMAGE."
  (unless (nelisp-gpu-server-up-p) (nelisp-gpu-server-start))
  (let* ((w (nelisp-gpu-draw-image-width image))
         (h (nelisp-gpu-draw-image-height image))
         (buffer (nelisp-gpu-draw--readback-buffer (* w h))))
    (nelisp-gpu-draw-copy image buffer :x 0 :y 0 :width w :height h :argb t
                          :level 0 :face 0)
    (nelisp-gpu-server-read-frame buffer 0 (* w h) w flip)))

(cl-defun nelisp-gpu-draw-ms-copy (color depth buffer &key write)
  "Move every sample of the 4-sample images COLOR and DEPTH.
They go into the resident BUFFER, or with WRITE from BUFFER into the images.
BUFFER holds three words per sample (RGBA8, 24 bit depth, stencil), sample S
of pixel (X, Y) at word (((Y * WIDTH) + X) * 4 + S) * 3.  With WRITE the depth
of a sample is set only when bit 31 of its depth word is set, because not all
devices give the 24 bits back unchanged."
  (nelisp-gpu-draw--call
   30 (nelisp-gpu-draw--u (nelisp-gpu-draw-image-handle color)
                          (nelisp-gpu-draw-image-handle depth)
                          buffer (if write 1 0))))

(defun nelisp-gpu-draw-mipmap (image)
  "Fill the smaller levels of IMAGE from level 0."
  (nelisp-gpu-draw--call
   23 (nelisp-gpu-draw--u (nelisp-gpu-draw-image-handle image))))

(defun nelisp-gpu-draw-resolve (source target x y w h &optional level face)
  "Copy the resolved rectangle of the 4-sample SOURCE into TARGET.
The rectangle of W by H at X, Y is the same in both."
  (nelisp-gpu-draw--call
   31 (nelisp-gpu-draw--u (nelisp-gpu-draw-image-handle source)
                          (nelisp-gpu-draw-image-handle target)
                          (or level 0) (or face 0) x y w h)))

(defun nelisp-gpu-draw-free-image (image)
  (nelisp-gpu-draw--call
   24 (nelisp-gpu-draw--u (nelisp-gpu-draw-image-handle image))))

;;;; Samplers and pipelines

(defun nelisp-gpu-draw--index (x list)
  (or (cl-position x list) (error "nelisp-gpu-draw: unknown value %S" x)))

(cl-defun nelisp-gpu-draw-sampler (&key (min 'nearest) (mag 'nearest) (mip 'none)
                                        (wrap-s 'repeat) (wrap-t 'repeat)
                                        (wrap-r 'repeat) compare)
  "Create a sampler and return its handle.
COMPARE, for a depth image, is one of `nelisp-gpu-draw--functions' and needs a
server that takes comparison samplers."
  (let ((filters '(nearest linear)) (wraps '(repeat clamp mirror)))
    (nelisp-gpu-draw--call
     25 (concat
       (nelisp-gpu-draw--u
         (nelisp-gpu-draw--index min filters)
         (nelisp-gpu-draw--index mag filters)
         (nelisp-gpu-draw--index mip '(none nearest linear))
         (nelisp-gpu-draw--index wrap-s wraps)
         (nelisp-gpu-draw--index wrap-t wraps)
         (nelisp-gpu-draw--index wrap-r wraps))
       (if compare
           (nelisp-gpu-draw--u
            (1+ (nelisp-gpu-draw--index compare
                                        '(never less equal lequal greater
                                          notequal gequal always))))
         ""))
     t)))

(defun nelisp-gpu-draw-free-sampler (sampler)
  (nelisp-gpu-draw--call 26 (nelisp-gpu-draw--u sampler)))

(defconst nelisp-gpu-draw--functions
  '(never less equal lequal greater notequal gequal always))
(defconst nelisp-gpu-draw--factors
  '(zero one src-color one-minus-src-color dst-color one-minus-dst-color
         src-alpha one-minus-src-alpha dst-alpha one-minus-dst-alpha
         constant-color one-minus-constant-color constant-alpha
         one-minus-constant-alpha src-alpha-saturate))
(defconst nelisp-gpu-draw--formats
  '(float1 float2 float3 float4 ubyte4-norm byte4-norm ubyte4 byte4
           ushort2-norm short2-norm ushort2 short2
           ushort4-norm short4-norm ushort4 short4))

(defun nelisp-gpu-draw--stencil (s)
  "Words of the stencil face S, (FAIL ZFAIL PASS FUNC COMPARE-MASK WRITE-MASK)."
  (let ((ops '(keep zero replace incr decr invert incr-wrap decr-wrap)))
    (if (null s) (nelisp-gpu-draw--u 0 0 0 7 255 255)
      (nelisp-gpu-draw--u
       (nelisp-gpu-draw--index (nth 0 s) ops)
       (nelisp-gpu-draw--index (nth 1 s) ops)
       (nelisp-gpu-draw--index (nth 2 s) ops)
       (nelisp-gpu-draw--index (nth 3 s) nelisp-gpu-draw--functions)
       (nth 4 s) (nth 5 s)))))

(cl-defun nelisp-gpu-draw-pipeline
    (vertex fragment &key (format 'rgba8) depth-buffer (samples 1)
            (topology 'triangles) (cull 'none) (front 'ccw) depth-test
            (depth-write t) stencil stencil-back blend (color-mask 15)
            polygon-offset bindings attributes)
  "Create (or find) a pipeline from the modules VERTEX and FRAGMENT.
DEPTH-BUFFER says that the target has a depth and stencil image.
DEPTH-TEST is a comparison function or nil.  BLEND is (SRC DST OP SRC-ALPHA
DST-ALPHA OP-ALPHA).  BINDINGS is a list of (STRIDE . INSTANCE-RATE),
ATTRIBUTES a list of (LOCATION BINDING FORMAT OFFSET)."
  (let* ((ops '(add subtract reverse-subtract min max))
         (state
          (concat
           (nelisp-gpu-draw--u
            (if (eq format 'rgba32f) 1 0) (if depth-buffer 1 0) samples
            (nelisp-gpu-draw--index
             topology '(points lines line-strip triangles triangle-strip
                               triangle-fan))
            (nelisp-gpu-draw--index cull '(none front back both))
            (nelisp-gpu-draw--index front '(ccw cw))
            (if depth-test 1 0) (if (and depth-test depth-write) 1 0)
            (nelisp-gpu-draw--index (or depth-test 'always)
                                    nelisp-gpu-draw--functions)
            (if stencil 1 0))
           (nelisp-gpu-draw--stencil stencil)
           (nelisp-gpu-draw--stencil (or stencil-back stencil))
           (nelisp-gpu-draw--u
            (if blend 1 0)
            (if blend (nelisp-gpu-draw--index (nth 0 blend) nelisp-gpu-draw--factors) 1)
            (if blend (nelisp-gpu-draw--index (nth 1 blend) nelisp-gpu-draw--factors) 0)
            (if blend (nelisp-gpu-draw--index (nth 2 blend) ops) 0)
            (if blend (nelisp-gpu-draw--index (nth 3 blend) nelisp-gpu-draw--factors) 1)
            (if blend (nelisp-gpu-draw--index (nth 4 blend) nelisp-gpu-draw--factors) 0)
            (if blend (nelisp-gpu-draw--index (nth 5 blend) ops) 0)
            color-mask (if polygon-offset 1 0))
           (nelisp-gpu-draw--f (or (car polygon-offset) 0)
                               (or (cadr polygon-offset) 0))
           (nelisp-gpu-draw--u (length bindings))
           (mapconcat (lambda (b) (nelisp-gpu-draw--u (car b) (if (cdr b) 1 0)))
                      bindings "")
           (nelisp-gpu-draw--u (length attributes))
           (mapconcat (lambda (a)
                        (nelisp-gpu-draw--u
                         (nth 0 a) (nth 1 a)
                         (nelisp-gpu-draw--index (nth 2 a) nelisp-gpu-draw--formats)
                         (nth 3 a)))
                      attributes ""))))
    (nelisp-gpu-draw--call
     27 (concat (nelisp-gpu-draw--u (length vertex)) (nelisp-gpu-draw--blob vertex)
                (nelisp-gpu-draw--u (length fragment))
                (nelisp-gpu-draw--blob fragment)
                (nelisp-gpu-draw--u (/ (length state) 4)) state)
     t)))

(defun nelisp-gpu-draw-free-pipeline (pipeline)
  (nelisp-gpu-draw--call 28 (nelisp-gpu-draw--u pipeline)))

;;;; Batches

(defvar nelisp-gpu-draw--last nil
  "(KEY HEAD . TAIL) of the last draw encoded.
The draws of a frame often differ in their uniforms only.")

(defun nelisp-gpu-draw--around (draw width height)
  "Return (HEAD . TAIL), the encoding of DRAW around its uniform block.
HEAD ends before the length of the block; WIDTH and HEIGHT are the target's."
  (let ((key (list width height
                   (plist-get draw :pipeline) (plist-get draw :viewport)
                   (plist-get draw :scissor) (plist-get draw :depth-range)
                   (plist-get draw :blend-color) (plist-get draw :stencil-ref)
                   (plist-get draw :line-width) (plist-get draw :push)
                   (plist-get draw :buffers) (plist-get draw :index)
                   (plist-get draw :textures) (plist-get draw :first)
                   (plist-get draw :count) (plist-get draw :instances))))
    (if (equal key (car nelisp-gpu-draw--last))
        (cdr nelisp-gpu-draw--last)
      (let* ((vp (or (plist-get draw :viewport) (list 0 0 width height)))
             (sc (or (plist-get draw :scissor) (list 0 0 width height)))
             (range (or (plist-get draw :depth-range) '(0 1)))
             (ref (or (plist-get draw :stencil-ref) 0))
             (index (plist-get draw :index))
             (textures (plist-get draw :textures))
             (head
              (concat
               (apply #'nelisp-gpu-draw--u (plist-get draw :pipeline) vp)
               (apply #'nelisp-gpu-draw--f range)
               (apply #'nelisp-gpu-draw--u sc)
               (apply #'nelisp-gpu-draw--f
                      (or (plist-get draw :blend-color) '(0 0 0 0)))
               (if (consp ref) (nelisp-gpu-draw--u (car ref) (cadr ref))
                 (nelisp-gpu-draw--u ref ref))
               (apply #'nelisp-gpu-draw--f (or (plist-get draw :line-width) 1)
                      (or (plist-get draw :push) '(0 0 0 0)))
               (nelisp-gpu-draw--u (length (plist-get draw :buffers)))
               (mapconcat (lambda (b) (nelisp-gpu-draw--u (car b) (cdr b)))
                          (plist-get draw :buffers) "")
               (if index
                   (nelisp-gpu-draw--u (pcase (nth 0 index) ('u16 1) ('u32 2)
                                              (_ (error "Bad index type")))
                                       (nth 1 index) (or (nth 2 index) 0))
                 (nelisp-gpu-draw--u 0))))
             (tail
              (concat
               (nelisp-gpu-draw--u (length textures))
               (mapconcat (lambda (x)
                            (nelisp-gpu-draw--u
                             (nth 0 x) (nelisp-gpu-draw-image-handle (nth 1 x))
                             (nth 2 x)))
                          textures "")
               (nelisp-gpu-draw--u (or (plist-get draw :first) 0)
                                   (plist-get draw :count)
                                   (or (plist-get draw :instances) 1)))))
        ;; The key holds the caller's lists: keep our own.
        (setq nelisp-gpu-draw--last (cons (copy-tree key) (cons head tail)))
        (cdr nelisp-gpu-draw--last)))))

(defun nelisp-gpu-draw--encode (draw width height)
  "Encode the plist DRAW for a target of WIDTH by HEIGHT."
  (let ((around (nelisp-gpu-draw--around draw width height))
        (uniform (or (plist-get draw :uniform) "")))
    (concat (car around)
            (nelisp-gpu-draw--u (length uniform))
            (nelisp-gpu-draw--blob uniform)
            (cdr around))))

(defun nelisp-gpu-draw--clear-modules ()
  "Return the two modules which fill the viewport with the push constant."
  (list
   (nelisp-gpu-spirv-assemble
    '((17 1) (14 0 1) (15 0 main "main" pos vi)
      (71 pos 11 0) (71 vi 11 42)
      (19 void) (33 fnty void) (22 float 32) (23 v4 float 4) (21 int 32 1)
      (32 pout 3 v4) (32 pin 1 int) (59 pout pos 3) (59 pin vi 1)
      (43 int one 1) (43 int two 2) (43 float f0 0) (43 float f1 #x3f800000)
      (54 void main 0 fnty) (248 entry)
      (61 int i vi)
      (196 int i2 i one) (199 int xi i2 two) (199 int yi i two)
      (128 int xi2 xi xi) (128 int yi2 yi yi)
      (111 float xf xi2) (111 float yf yi2)
      (131 float x xf f1) (131 float y yf f1)
      (80 v4 p x y f0 f1) (62 pos p) (253) (56)))
   (nelisp-gpu-spirv-assemble
    '((17 1) (14 0 1) (15 4 main "main" out) (16 main 7)
      (71 out 30 0) (71 pcs 2) (72 pcs 0 35 0)
      (19 void) (33 fnty void) (22 float 32) (23 v4 float 4) (21 int 32 1)
      (30 pcs v4) (32 ppc 9 pcs) (59 ppc pc 9) (32 ppcv 9 v4)
      (32 pout 3 v4) (59 pout out 3) (43 int zero 0)
      (54 void main 0 fnty) (248 entry)
      (65 ppcv ptr pc zero) (61 v4 c ptr) (62 out c) (253) (56)))))

(defun nelisp-gpu-draw--clear-pipeline (target depth color-mask stencil-mask)
  (let ((key (list nelisp-gpu--server-proc (nelisp-gpu-draw-image-format target)
                   depth (nelisp-gpu-draw-image-samples target)
                   color-mask stencil-mask)))
    (or (cdr (assoc key nelisp-gpu-draw--clear-cache))
        (let* ((modules (nelisp-gpu-draw--clear-modules))
               (p (nelisp-gpu-draw-pipeline
                   (car modules) (cadr modules)
                   :format (if (= 1 (nelisp-gpu-draw-image-format target))
                               'rgba32f 'rgba8)
                   :depth-buffer depth
                   :samples (nelisp-gpu-draw-image-samples target)
                   :color-mask color-mask
                   :stencil (and stencil-mask
                                 (list 'replace 'replace 'replace 'always
                                       255 stencil-mask)))))
          (push (cons key p) nelisp-gpu-draw--clear-cache)
          p))))

(cl-defun nelisp-gpu-draw-batch (target draws &key depth (level 0) (face 0)
                                        clear-color clear-depth clear-stencil no-flip
                                        rect (color-mask 15) (stencil-mask 255))
  "Run DRAWS on the image TARGET in one submission.
With NO-FLIP the viewport is not flipped (clip space -y is up).
Without the CLEAR arguments the previous contents are kept.  They clear RECT,
\(X Y W H), by default the whole level; CLEAR-COLOR is (R G B A).  COLOR-MASK
and STENCIL-MASK restrict the clearing.  Each of DRAWS is a plist of
:pipeline :count and optionally :first :instances :buffers ((HANDLE . BYTE
OFFSET)...) :index (u16|u32 HANDLE OFFSET) :uniform :textures ((UNIT IMAGE
SAMPLER)...) :viewport :depth-range :scissor :blend-color :stencil-ref
:line-width :push."
  (let* ((w (max 1 (ash (nelisp-gpu-draw-image-width target) (- level))))
         (h (max 1 (ash (nelisp-gpu-draw-image-height target) (- level))))
         (r (or rect (list 0 0 w h)))
         ;; Masked clears are drawn; the server clears what is left.
         (mask-color (and clear-color (/= color-mask 15)))
         (mask-stencil (and clear-stencil (/= stencil-mask 255)))
         (bits (logior (if (and clear-color (not mask-color)) 1 0)
                       (if clear-depth 2 0)
                       (if (and clear-stencil (not mask-stencil)) 4 0)
                       (if no-flip 8 0)))
         (masked
          (and (or mask-color mask-stencil)
               (list :pipeline (nelisp-gpu-draw--clear-pipeline
                                target (and depth t)
                                (if mask-color color-mask 0)
                                (and mask-stencil stencil-mask))
                     :scissor r :stencil-ref (or clear-stencil 0)
                     :push (or clear-color '(0 0 0 0)) :count 3)))
         (all (if masked (cons masked draws) draws)))
    (nelisp-gpu-draw--call
     29 (concat
         (nelisp-gpu-draw--u
          (nelisp-gpu-draw-image-handle target) level face
          (if depth (nelisp-gpu-draw-image-handle depth) nelisp-gpu-draw--none)
          bits)
         (apply #'nelisp-gpu-draw--f (or clear-color '(0 0 0 0)))
         (nelisp-gpu-draw--f (or clear-depth 1))
         (apply #'nelisp-gpu-draw--u (or clear-stencil 0) r)
         (nelisp-gpu-draw--u (length all))
         (mapconcat (lambda (d) (nelisp-gpu-draw--encode d w h)) all "")))))

(provide 'nelisp-gpu-draw)
;;; nelisp-gpu-draw.el ends here
