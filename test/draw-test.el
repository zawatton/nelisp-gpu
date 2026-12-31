;;; draw-test.el --- triangles on the GPU server  -*- lexical-binding: t; -*-

;; SPDX-License-Identifier: GPL-3.0-or-later

;;; Code:

(add-to-list 'load-path (expand-file-name "lisp"))
(add-to-list 'load-path (expand-file-name "test"))
(require 'nelisp-gpu-draw)
(require 'draw-shaders)

(defvar draw-test-failures 0)

(defun draw-test-check (name ok &optional detail)
  (unless ok (setq draw-test-failures (1+ draw-test-failures)))
  (princ (format "%s %s %s\n" (if ok "ok  " "FAIL") name
                 (if ok "" (or detail "")))))

(defmacro draw-test-refused (name &rest body)
  `(draw-test-check ,name (condition-case nil (progn ,@body nil) (error t))))

(defun draw-test-buffer (numbers)
  (nelisp-gpu-server-upload-bytes-file
   (nelisp-gpu--floats-bytes
    (list (apply #'vector (mapcar #'float numbers))))))

(defun draw-test-words (words)
  (nelisp-gpu-server-upload-bytes-file
   (mapconcat #'nelisp-gpu--u32-bytes words "")))

(defun draw-test-vertices (list)
  "Buffer of position and colour from LIST of (X Y Z R G B A)."
  (draw-test-buffer
   (apply #'append
          (mapcar (lambda (v) (list (nth 0 v) (nth 1 v) (nth 2 v) 1
                                    (nth 3 v) (nth 4 v) (nth 5 v) (nth 6 v)))
                  list))))

(defun draw-test-pixel (bytes x y &optional width)
  (let ((i (* 4 (+ x (* y (or width 64))))))
    (list (aref bytes i) (aref bytes (+ i 1)) (aref bytes (+ i 2))
          (aref bytes (+ i 3)))))

(defun draw-test-near (a b &optional tolerance)
  (cl-every (lambda (x y) (<= (abs (- x y)) (or tolerance 1))) a b))

(defconst draw-test-attributes
  '((0 0 float4 0) (1 0 float4 16)))

(defun draw-test-pipeline (vs fs &rest keys)
  (apply #'nelisp-gpu-draw-pipeline vs fs
         (append keys (list :bindings '((32))
                            :attributes draw-test-attributes))))

(defun draw-test-run ()
  (let* ((vs (draw-shaders-vertex)) (fs (draw-shaders-color))
         (white (nelisp-gpu--floats-bytes (list (vector 1.0 1.0 1.0 1.0))))
         (img (nelisp-gpu-draw-image 64 64))
         (ds (nelisp-gpu-draw-image 64 64 :kind 'depth))
         (p (draw-test-pipeline vs fs))
         ;; Lower left half in clip space: below the diagonal on screen.
         (tri (draw-test-vertices '((-1 -1 0 1 0 0 1) (1 -1 0 1 0 0 1)
                                    (-1 1 0 1 0 0 1))))
         (draw (list :pipeline p :buffers (list (cons tri 0)) :uniform white
                     :count 3))
         px)
    (cl-flet ((with (base &rest more) (append more base))
              (read () (nelisp-gpu-draw-read img)))
      (nelisp-gpu-draw-batch img nil :clear-color '(0 0.5 1 1))
      (draw-test-check "clear" (draw-test-near (draw-test-pixel (read) 33 21)
                                               '(0 128 255 255)))
      (nelisp-gpu-draw-batch img nil :clear-color '(1 1 1 1) :color-mask 2
                             :rect '(0 0 10 10))
      (setq px (read))
      (draw-test-check "masked rectangle clear"
                       (and (draw-test-near (draw-test-pixel px 5 5) '(0 255 255 255))
                            (draw-test-near (draw-test-pixel px 15 5) '(0 128 255 255))))
      (nelisp-gpu-draw-batch img (list draw) :clear-color '(0 0 0 0))
      (setq px (read))
      (draw-test-check "triangle"
                       (and (equal (draw-test-pixel px 10 50) '(255 0 0 255))
                            (equal (draw-test-pixel px 50 10) '(0 0 0 0)))
                       (list (draw-test-pixel px 10 50) (draw-test-pixel px 50 10)))
      (let ((argb (nelisp-gpu-draw-read img :argb t)))
        (draw-test-check "ARGB32 read"
                         (equal (draw-test-pixel argb 10 50) '(0 0 255 255))))
      (dolist (case '((back (255 0 0 255)) (front (0 0 0 0))))
        (nelisp-gpu-draw-batch
         img (list (with draw :pipeline (draw-test-pipeline vs fs :cull (car case))))
         :clear-color '(0 0 0 0))
        (draw-test-check (format "cull %s" (car case))
                         (equal (draw-test-pixel (read) 10 50) (cadr case))))
      (nelisp-gpu-draw-batch img (list (with draw :scissor '(0 40 8 8)))
                             :clear-color '(0 0 0 0))
      (setq px (read))
      (draw-test-check "scissor"
                       (and (equal (draw-test-pixel px 4 44) '(255 0 0 255))
                            (equal (draw-test-pixel px 10 50) '(0 0 0 0))))
      ;; r grows to the right, g grows upwards.
      (let ((quad (draw-test-vertices
                   '((-1 -1 0 0 0 0 1) (1 -1 0 1 0 0 1) (-1 1 0 0 1 0 1)
                     (1 1 0 1 1 0 1)))))
        (nelisp-gpu-draw-batch
         img (list (with draw :pipeline (draw-test-pipeline
                                         vs fs :topology 'triangle-strip)
                         :buffers (list (cons quad 0)) :count 4)))
        (draw-test-check
         "interpolated colours"
         (draw-test-near (draw-test-pixel (read) 20 12)
                         (list (round (* 255 (/ 20.5 64)))
                               (round (* 255 (- 1 (/ 12.5 64)))) 0 255))))
      ;; Depth: the far green triangle stays behind the near red one.
      (let* ((far (draw-test-vertices '((-1 -1 0.8 0 1 0 1) (1 -1 0.8 0 1 0 1)
                                        (-1 1 0.8 0 1 0 1))))
             (dp (draw-test-pipeline vs fs :depth-buffer t :depth-test 'lequal)))
        (nelisp-gpu-draw-batch
         img (list (with draw :pipeline dp)
                   (with draw :pipeline dp :buffers (list (cons far 0))))
         :depth ds :clear-color '(0 0 0 0) :clear-depth 1)
        (draw-test-check "depth test"
                         (equal (draw-test-pixel (read) 10 50) '(255 0 0 255))))
      ;; Stencil: mark the triangle, then paint only where marked.
      (let ((mark (draw-test-pipeline
                   vs fs :depth-buffer t :color-mask 0
                   :stencil '(keep keep replace always 255 255)))
            (use (draw-test-pipeline
                  vs fs :depth-buffer t
                  :stencil '(keep keep keep equal 255 255)))
            (all (draw-test-vertices '((-1 -1 0 0 0 1 1) (3 -1 0 0 0 1 1)
                                       (-1 3 0 0 0 1 1)))))
        (nelisp-gpu-draw-batch
         img (list (with draw :pipeline mark :stencil-ref 5)
                   (with draw :pipeline use :stencil-ref 5
                         :buffers (list (cons all 0))))
         :depth ds :clear-color '(0 0 0 0) :clear-stencil 0)
        (setq px (read))
        (draw-test-check "stencil"
                         (and (equal (draw-test-pixel px 10 50) '(0 0 255 255))
                              (equal (draw-test-pixel px 50 10) '(0 0 0 0)))))
      ;; Blending.
      (let* ((bp (draw-test-pipeline
                  vs fs :blend '(src-alpha one-minus-src-alpha add
                                           one zero add)))
             (dst '(0.2 0.4 0.6 1)) (src '(1.0 0.5 0.0 0.5))
             (tint (nelisp-gpu--floats-bytes (list (vector 1.0 0.5 0.0 0.5)))))
        (nelisp-gpu-draw-batch
         img (list (with draw :pipeline bp :uniform tint
                         :buffers (list (cons (draw-test-vertices
                                               '((-1 -1 0 1 1 1 1) (3 -1 0 1 1 1 1)
                                                 (-1 3 0 1 1 1 1)))
                                              0))))
         :clear-color dst)
        (draw-test-check
         "blending"
         (draw-test-near
          (draw-test-pixel (read) 30 30)
          (append (cl-mapcar (lambda (s d) (round (* 255 (+ (* s 0.5) (* d 0.5)))))
                             (cl-subseq src 0 3) (cl-subseq dst 0 3))
                  (list 128)))))
      ;; Indexed, both widths.
      (let ((four (draw-test-vertices
                   '((-1 -1 0 1 0 1 1) (1 -1 0 1 0 1 1) (-1 1 0 1 0 1 1)
                     (1 1 0 1 0 1 1))))
            (i32 (draw-test-words '(1 3 2)))
            (i16 (draw-test-words (list (logior 1 (ash 3 16)) 2))))
        (dolist (case (list (list 'u32 i32) (list 'u16 i16)))
          (nelisp-gpu-draw-batch
           img (list (with draw :buffers (list (cons four 0))
                           :index (list (car case) (cadr case) 0)))
           :clear-color '(0 0 0 0))
          (setq px (read))
          (draw-test-check (format "index %s" (car case))
                           (and (equal (draw-test-pixel px 50 10) '(255 0 255 255))
                                (equal (draw-test-pixel px 10 50) '(0 0 0 0)))))
        (draw-test-refused
         "index beyond the vertex buffer"
         (nelisp-gpu-draw-batch
          img (list (with draw :buffers (list (cons four 0))
                          :index (list 'u32 (draw-test-words '(0 1 99)) 0))))))
      ;; Instancing: two small triangles moved apart.
      (let* ((ip (nelisp-gpu-draw-pipeline
                  (draw-shaders-vertex t) fs :bindings '((32) (16 . t))
                  :attributes (append draw-test-attributes '((2 1 float4 0)))))
             (small (draw-test-vertices '((0 0 0 1 1 0 1) (0.5 0 0 1 1 0 1)
                                          (0 0.5 0 1 1 0 1))))
             (offs (draw-test-buffer '(-1 0 0 0 0 -1 0 0))))
        (nelisp-gpu-draw-batch
         img (list (with draw :pipeline ip :instances 2
                         :buffers (list (cons small 0) (cons offs 0))))
         :clear-color '(0 0 0 0))
        (setq px (read))
        (draw-test-check "instancing"
                         (and (equal (draw-test-pixel px 3 29) '(255 255 0 255))
                              (equal (draw-test-pixel px 35 61) '(255 255 0 255))
                              (equal (draw-test-pixel px 45 20) '(0 0 0 0))))
        (draw-test-refused
         "instances beyond the buffer"
         (nelisp-gpu-draw-batch
          img (list (with draw :pipeline ip :instances 3
                          :buffers (list (cons small 0) (cons offs 0)))))))
      ;; Four samples resolve to partial coverage on the edge.
      (let ((ms (nelisp-gpu-draw-image 64 64 :samples 4)))
        (nelisp-gpu-draw-batch
         ms (list (with draw :pipeline (draw-test-pipeline vs fs :samples 4)))
         :clear-color '(0 0 0 0))
        (setq px (nelisp-gpu-draw-read ms))
        (draw-test-check
         "four samples"
         (and (equal (draw-test-pixel px 10 50) '(255 0 0 255))
              (cl-some (lambda (i) (< 0 (car (draw-test-pixel px i i)) 255))
                       (number-sequence 4 59)))))
      ;; Textures: a 2x2 checker on a strip.
      (let* ((tex (nelisp-gpu-draw-image 2 2 :kind 'texture :levels 2))
             (quad (draw-test-vertices
                    '((-1 -1 0 0 1 0 0) (1 -1 0 1 1 0 0) (-1 1 0 0 0 0 0)
                      (1 1 0 1 0 0 0))))
             (tp (draw-test-pipeline vs (draw-shaders-texture)
                                     :topology 'triangle-strip))
             (near (nelisp-gpu-draw-sampler :wrap-s 'clamp :wrap-t 'clamp))
             (lin (nelisp-gpu-draw-sampler :min 'linear :mag 'linear
                                           :wrap-s 'clamp :wrap-t 'clamp))
             (d (with draw :pipeline tp :buffers (list (cons quad 0)) :count 4)))
        (nelisp-gpu-draw-write
         tex (unibyte-string 255 0 0 255  0 255 0 255  0 0 255 255  255 255 255 255)
         0 0 2 2)
        (nelisp-gpu-draw-batch img (list (with d :textures (list (list 0 tex near)))))
        (setq px (read))
        (draw-test-check "nearest texture"
                         (and (equal (draw-test-pixel px 10 10) '(255 0 0 255))
                              (equal (draw-test-pixel px 50 10) '(0 255 0 255))
                              (equal (draw-test-pixel px 10 50) '(0 0 255 255))))
        (nelisp-gpu-draw-batch img (list (with d :textures (list (list 0 tex lin)))))
        ;; Pixel (31,10): u = 31.5/64, between the two top texels.
        (let ((f (- (* 2 (/ 31.5 64)) 0.5)))
          (draw-test-check
           "linear texture"
           (draw-test-near (draw-test-pixel (read) 31 10)
                           (list (round (* 255 (- 1 f))) (round (* 255 f)) 0 255) 2)))
        (nelisp-gpu-draw-batch img (list d))
        (draw-test-check "unbound unit samples black"
                         (equal (draw-test-pixel (read) 10 10) '(0 0 0 255)))
        (nelisp-gpu-draw-mipmap tex)
        (draw-test-check
         "mipmap"
         (draw-test-near (draw-test-pixel
                          (nelisp-gpu-draw-read tex :level 1) 0 0 1)
                         '(128 128 128 255) 2))
        (draw-test-refused "texture is the target"
                           (nelisp-gpu-draw-batch
                            tex (list (with d :textures (list (list 0 tex near))))))
        (draw-test-refused "unit out of range"
                           (nelisp-gpu-draw-batch
                            img (list (with d :textures (list (list 16 tex near))))))
        (draw-test-refused "write outside the level"
                           (nelisp-gpu-draw-write tex (make-string 16 0) 1 1 2 2))
        (draw-test-refused "write of the wrong length"
                           (nelisp-gpu-draw-write tex (make-string 4 0) 0 0 2 2))
        (nelisp-gpu-draw-free-sampler near)
        (draw-test-refused "freed sampler"
                           (nelisp-gpu-draw-batch
                            img (list (with d :textures (list (list 0 tex near))))))
        (nelisp-gpu-draw-free-image tex)
        (draw-test-refused "freed image" (nelisp-gpu-draw-read tex)))
      (let ((cube (nelisp-gpu-draw-image 8 8 :kind 'texture :cube t))
            (f (nelisp-gpu-draw-image 4 4 :format 'rgba32f)))
        (nelisp-gpu-draw-batch cube nil :face 5 :clear-color '(1 0 0 1))
        (draw-test-check "cube face"
                         (equal (draw-test-pixel
                                 (nelisp-gpu-draw-read cube :face 5) 3 3 8)
                                '(255 0 0 255)))
        (nelisp-gpu-draw-batch f nil :clear-color '(2 0 0 1))
        (let ((b (nelisp-gpu-draw-read f)))
          (draw-test-check "rgba32f target"
                           (and (= (length b) 256)
                                (equal (substring b 0 4)
                                       (nelisp-gpu--floats-bytes (list (vector 2.0))))))))
      ;; Refusals.
      (draw-test-refused "huge image" (nelisp-gpu-draw-image 100000 4))
      (draw-test-refused "no size" (nelisp-gpu-draw-image 0 4))
      (draw-test-refused "too many levels" (nelisp-gpu-draw-image 4 4 :levels 9))
      (draw-test-refused "bad samples" (nelisp-gpu-draw-image 4 4 :samples 3))
      (draw-test-refused "sRGB target"
        (nelisp-gpu-draw-image 4 4 :format 'srgba8))
      (draw-test-refused "sRGB depth"
        (nelisp-gpu-draw-image 4 4 :kind 'depth :format 'srgba8))
      (draw-test-refused "bad comparison"
        (nelisp-gpu-draw--call 25 (nelisp-gpu-draw--u 0 0 0 0 0 0 9) t))
      (draw-test-check "comparison sampler"
        (nelisp-gpu-draw-sampler :compare 'lequal))
      (draw-test-refused "resolve from one sample"
        (let ((a (nelisp-gpu-draw-image 4 4)) (b (nelisp-gpu-draw-image 4 4)))
          (nelisp-gpu-draw-resolve a b 0 0 4 4)))
      (draw-test-refused "resolve outside"
        (let ((a (nelisp-gpu-draw-image 4 4 :samples 4))
              (b (nelisp-gpu-draw-image 4 4)))
          (nelisp-gpu-draw-resolve a b 2 0 4 4)))
      (draw-test-refused "unknown format"
        (nelisp-gpu-draw--call 20 (nelisp-gpu-draw--u 2 3 4 4 1 1 0)))
      (draw-test-refused "not SPIR-V"
                         (draw-test-pipeline (make-string 64 1) fs))
      (draw-test-refused "truncated module"
                         (draw-test-pipeline (substring vs 0 -4) fs))
      (draw-test-refused "stages swapped" (draw-test-pipeline fs vs))
      (draw-test-refused "missing attribute" (nelisp-gpu-draw-pipeline vs fs))
      (draw-test-refused "bad stride"
                         (nelisp-gpu-draw-pipeline
                          vs fs :bindings '((3)) :attributes draw-test-attributes))
      (draw-test-refused "bad pipeline handle"
                         (nelisp-gpu-draw-batch img (list (with draw :pipeline 999))))
      (draw-test-refused "pipeline of another target"
                         (nelisp-gpu-draw-batch
                          img (list (with draw :pipeline
                                          (draw-test-pipeline vs fs :samples 4)))))
      (draw-test-refused "bad buffer handle"
                         (nelisp-gpu-draw-batch
                          img (list (with draw :buffers '((4000 . 0))))))
      (draw-test-refused "vertex buffer too short"
                         (nelisp-gpu-draw-batch img (list (with draw :count 4))))
      (draw-test-refused "uniform too large"
                         (nelisp-gpu-draw-batch
                          img (list (with draw :uniform (make-string 16388 0)))))
      (draw-test-refused "bad viewport"
                         (nelisp-gpu-draw-batch
                          img (list (with draw :viewport '(0 0 100000 4)))))
      (draw-test-refused "clear outside"
                         (nelisp-gpu-draw-batch img nil :clear-color '(0 0 0 0)
                                                :rect '(60 0 10 10)))
      (draw-test-refused "depth too small"
                         (nelisp-gpu-draw-batch
                          (nelisp-gpu-draw-image 128 128) nil :depth ds))
      (draw-test-refused "copy to a short buffer"
                         (nelisp-gpu-draw-copy img (draw-test-words '(0))))
      (draw-test-refused "truncated request"
                         (nelisp-gpu-draw--call 29 (nelisp-gpu-draw--u 0 0)))
      (draw-test-refused "freed pipeline twice"
                         (let ((q (draw-test-pipeline vs fs :topology 'points)))
                           (nelisp-gpu-draw-free-pipeline q)
                           (nelisp-gpu-draw-free-pipeline q)))
      (nelisp-gpu-draw-batch img (list draw) :clear-color '(0 0 0 0))
      (draw-test-check "server still draws"
                       (equal (draw-test-pixel (read) 10 50) '(255 0 0 255))))))

(unwind-protect
    (condition-case err (draw-test-run)
      (error (draw-test-check "run" nil err)))
  (when (and (getenv "DRAW_TEST_REASONS") (get-buffer " *vkserver-stderr*"))
    (princ (with-current-buffer " *vkserver-stderr*" (buffer-string))))
  (nelisp-gpu-server-stop))
(princ (format "draw-test: %d failures\n" draw-test-failures))
(when noninteractive (kill-emacs (if (zerop draw-test-failures) 0 1)))
