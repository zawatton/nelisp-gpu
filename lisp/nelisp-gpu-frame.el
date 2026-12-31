;;; nelisp-gpu-frame.el --- draw pictures which stay on the GPU  -*- lexical-binding: t; -*-

;; SPDX-License-Identifier: GPL-3.0-or-later

;; A frame is a resident buffer of WIDTH*HEIGHT packed ARGB32 words with
;; straight (not premultiplied) alpha; in memory the bytes are B G R A.
;; `nelisp-gpu-frame-render' turns a list of drawing commands into one
;; batch, hence one submission, and no pixel reaches Lisp until
;; `nelisp-gpu-frame-bytes' or `nelisp-gpu-frame-write' is called.

;;; Code:

(require 'cl-lib)
(require 'nelisp-gpu-kernels)
(require 'nelisp-gpu-server)

;;;; Kernels

(defconst nelisp-gpu-frame--over
  '((when (> a 0)
      (declare d :uint (bitcast-u (aref D p)))
      (declare wt :uint (/ (+ (* (>> d 24) (- 255 a)) 127) 255))
      (declare oa :uint (+ a wt))
      (declare hf :uint (>> oa 1))
      (declare cr :uint (/ (+ (+ (* (& (>> sc 16) 255) a)
                                 (* (& (>> d 16) 255) wt)) hf) oa))
      (declare cg :uint (/ (+ (+ (* (& (>> sc 8) 255) a)
                                 (* (& (>> d 8) 255) wt)) hf) oa))
      (declare cb :uint (/ (+ (+ (* (& sc 255) a) (* (& d 255) wt)) hf) oa))
      (store (aref D p)
             (bitcast-f (bor (bor (<< oa 24) (<< cr 16))
                             (bor (<< cg 8) cb))))))
  "Source-over of SC with effective alpha A on pixel P of D.")

(defun nelisp-gpu-frame--area (&rest body)
  "Kernel body running BODY for each pixel of the w by h area at x, y.
It binds i, j (inside the area), px, py and the pixel index p."
  (list (list 'declare 'n :uint '(gid-x))
        (append (list 'when '(< n (* w h))
                      '(declare i :uint (% n w))
                      '(declare j :uint (/ n w))
                      '(declare px :uint (+ x i))
                      '(declare py :uint (+ y j))
                      '(declare p :uint (+ (* py W) px)))
                body)))

(defun nelisp-gpu-frame--lut-over (q)
  "Statements blending entry Q of the 1024 word table L, Q clamped to 0..1."
  (append
   (list '(declare k :uint 0)
         (list 'when (list '> q 0.0)
               (list 'set 'k (list 'uint (list '+ (list '* q 1023.0) 0.5))))
         (list 'when (list '>= q 1.0) '(set k 1023))
         '(declare sc :uint (bitcast-u (aref L k)))
         '(declare a :uint (>> sc 24)))
   nelisp-gpu-frame--over))

(defconst nelisp-gpu-frame-kernels
  (list
   (cons 'frame-clear
         '(:buffers (D) :push (n color) :local-size 64
           :body ((declare i :uint (gid-x))
                  (when (< i n) (store (aref D i) (bitcast-f color))))))
   (cons 'frame-rect
         (list :buffers '(D) :push '(x y w h color W) :local-size 64
               :body (apply #'nelisp-gpu-frame--area
                            '(declare sc :uint color)
                            '(declare a :uint (>> color 24))
                            nelisp-gpu-frame--over)))
   ;; M holds one coverage byte per mask pixel, four to a word.
   (cons 'frame-mask
         (list :buffers '(D M) :push '(x y w h color W mw ox oy) :local-size 64
               :body (apply #'nelisp-gpu-frame--area
                            '(declare mi :uint (+ (* (+ oy j) mw) (+ ox i)))
                            '(declare mv :uint
                                      (& (>> (bitcast-u (aref M (>> mi 2)))
                                             (<< (& mi 3) 3))
                                         255))
                            '(declare sc :uint color)
                            '(declare a :uint (/ (+ (* (>> color 24) mv) 127) 255))
                            nelisp-gpu-frame--over)))
   (cons 'frame-linear
         (list :buffers '(D L) :push '(x y w h W x0 y0 dx dy) :local-size 64
               :body (apply
                      #'nelisp-gpu-frame--area
                      '(declare fx :float (bitcast-f dx))
                      '(declare fy :float (bitcast-f dy))
                      '(declare q :float
                                (/ (+ (* (- (+ (float px) 0.5) (bitcast-f x0)) fx)
                                      (* (- (+ (float py) 0.5) (bitcast-f y0)) fy))
                                   (+ (* fx fx) (* fy fy))))
                      (nelisp-gpu-frame--lut-over 'q))))
   (cons 'frame-radial
         (list
          :buffers '(D L) :push '(x y w h W x0 y0 r0 dx dy dr) :local-size 64
          :body
          (apply
           #'nelisp-gpu-frame--area
           '(declare fr :float (bitcast-f r0))
           '(declare fx :float (bitcast-f dx))
           '(declare fy :float (bitcast-f dy))
           '(declare fdr :float (bitcast-f dr))
           '(declare ux :float (- (+ (float px) 0.5) (bitcast-f x0)))
           '(declare uy :float (- (+ (float py) 0.5) (bitcast-f y0)))
           '(declare qa :float (- (+ (* fx fx) (* fy fy)) (* fdr fdr)))
           '(declare qb :float (+ (+ (* ux fx) (* uy fy)) (* fr fdr)))
           '(declare qc :float (- (+ (* ux ux) (* uy uy)) (* fr fr)))
           '(declare flat :uint 0)
           '(when (< qa 0.000000001)
              (when (> qa -0.000000001) (set flat 1)))
           '(declare found :uint 0)
           '(declare q :float 0.0)
           '(when (= flat 1)
              (when (> (* qb qb) 0.0)
                (set q (/ qc (* 2.0 qb)))
                (when (>= (+ fr (* q fdr)) 0.0) (set found 1))))
           '(when (= flat 0)
              (declare disc :float (- (* qb qb) (* qa qc)))
              (when (>= disc 0.0)
                (declare root :float (sqrt disc))
                (declare hi :float (/ (+ qb root) qa))
                (declare lo :float (/ (- qb root) qa))
                (when (< hi lo)
                  (declare t0 :float hi)
                  (set hi lo)
                  (set lo t0))
                (when (>= (+ fr (* lo fdr)) 0.0) (set q lo) (set found 1))
                (when (>= (+ fr (* hi fdr)) 0.0) (set q hi) (set found 1))))
           (list (append '(when (= found 1))
                         (nelisp-gpu-frame--lut-over 'q))))))
   ;; Nearest sampling at pixel centres, in integers.
   (cons 'frame-picture
         (list :buffers '(D S)
               :push '(x y w h W ox oy sw sh dw dh ga) :local-size 64
               :body (apply
                      #'nelisp-gpu-frame--area
                      '(declare u :uint (/ (* (+ (* 2 (+ ox i)) 1) sw) (* 2 dw)))
                      '(declare v :uint (/ (* (+ (* 2 (+ oy j)) 1) sh) (* 2 dh)))
                      '(declare sc :uint (bitcast-u (aref S (+ (* v sw) u))))
                      '(declare a :uint (/ (+ (* (>> sc 24) ga) 127) 255))
                      nelisp-gpu-frame--over)))
   ;; One box pass along rows (step 1) or columns.  Outside counts as zero.
   (cons 'frame-box
         '(:buffers (S D) :push (total len step r) :local-size 64
           :body ((declare p :uint (gid-x))
                  (when (< p total)
                    (declare pos :uint (% (/ p step) len))
                    (declare base :uint (- p (* pos step)))
                    (declare ca :uint 0)
                    (declare cr :uint 0)
                    (declare cg :uint 0)
                    (declare cb :uint 0)
                    (declare size :uint (+ (* 2 r) 1))
                    (for (k 0 size)
                      (declare at :uint (+ pos k))
                      (when (>= at r)
                        (when (< (- at r) len)
                          (declare c :uint
                                   (bitcast-u
                                    (aref S (+ base (* (- at r) step)))))
                          (set ca (+ ca (>> c 24)))
                          (set cr (+ cr (& (>> c 16) 255)))
                          (set cg (+ cg (& (>> c 8) 255)))
                          (set cb (+ cb (& c 255))))))
                    (declare h :uint (>> size 1))
                    (store (aref D p)
                           (bitcast-f
                            (bor (bor (<< (/ (+ ca h) size) 24)
                                      (<< (/ (+ cr h) size) 16))
                                 (bor (<< (/ (+ cg h) size) 8)
                                      (/ (+ cb h) size))))))))))
  "Kernels of the frame path, in the form of `nelisp-gpu-kernels'.")

(defconst nelisp-gpu-frame--registered
  (dolist (kernel nelisp-gpu-frame-kernels t)
    (unless (assq (car kernel) nelisp-gpu-kernels)
      (setq nelisp-gpu-kernels (append nelisp-gpu-kernels (list kernel))))))

;;;; Frames

(cl-defstruct (nelisp-gpu-frame (:constructor nelisp-gpu-frame--make)
                                (:copier nil))
  handle width height scratch)

(defvar nelisp-gpu-frame--luts nil
  "Alist (STOPS . HANDLE) of gradient tables on the running server.")
(defvar nelisp-gpu-frame--server nil
  "Server process for which `nelisp-gpu-frame--luts' is valid.")

(defun nelisp-gpu-frame-create (width height)
  "Return a transparent WIDTH by HEIGHT frame on the running server."
  (nelisp-gpu-frame--make
   :handle (nelisp-gpu-server-alloc (* width height))
   :width width :height height))

(defun nelisp-gpu-frame-from-bytes (width height bytes)
  "Return a frame of the given size holding BYTES (B G R A per pixel)."
  (unless (= (length bytes) (* 4 width height))
    (error "nelisp-gpu-frame: %d bytes for %dx%d" (length bytes) width height))
  (nelisp-gpu-frame--make
   :handle (nelisp-gpu-server-upload-bytes-file bytes)
   :width width :height height))

(defun nelisp-gpu-frame-mask (bytes)
  "Upload coverage BYTES, one per pixel row by row; return a buffer handle."
  (let ((rest (% (- 4 (% (length bytes) 4)) 4)))
    (nelisp-gpu-server-upload-bytes-file
     (if (= rest 0) bytes (concat bytes (make-string rest 0))))))

(defun nelisp-gpu-frame-free (frame)
  "Release the buffers of FRAME."
  (nelisp-gpu-server-free (nelisp-gpu-frame-handle frame))
  (when (nelisp-gpu-frame-scratch frame)
    (nelisp-gpu-server-free (nelisp-gpu-frame-scratch frame))))

(defun nelisp-gpu-frame-bytes (frame)
  "Return the pixels of FRAME as a unibyte string of B G R A bytes."
  (let ((n (* (nelisp-gpu-frame-width frame) (nelisp-gpu-frame-height frame))))
    ;; A shared-memory file is quicker than the pipe, and works everywhere.
    (nelisp-gpu-server-read-file (nelisp-gpu-frame-handle frame) 0 n)))

(defun nelisp-gpu-frame-write (frame path)
  "Write the pixels of FRAME to PATH."
  (nelisp-gpu-server-write-file
   (nelisp-gpu-frame-handle frame) 0
   (* (nelisp-gpu-frame-width frame) (nelisp-gpu-frame-height frame)) path))

(defun nelisp-gpu-frame--channel (a b f shift)
  (let ((ca (logand (ash a (- shift)) 255))
        (cb (logand (ash b (- shift)) 255)))
    (ash (round (+ ca (* f (- cb ca)))) shift)))

(defun nelisp-gpu-frame--lut-bytes (stops)
  "Return the 1024 entry colour table of STOPS, ((OFFSET . ARGB) ...)."
  (let ((entries nil))
    (dotimes (i 1024)
      (let ((q (/ i 1023.0)))
        (while (and (cdr stops) (>= q (car (cadr stops))))
          (setq stops (cdr stops)))
        (let* ((a (car stops))
               (b (cadr stops))
               (color
                (if (or (null b) (<= q (car a)))
                    (cdr a)
                  (let ((f (/ (- q (car a)) (float (- (car b) (car a))))))
                    (logior (nelisp-gpu-frame--channel (cdr a) (cdr b) f 24)
                            (nelisp-gpu-frame--channel (cdr a) (cdr b) f 16)
                            (nelisp-gpu-frame--channel (cdr a) (cdr b) f 8)
                            (nelisp-gpu-frame--channel (cdr a) (cdr b) f 0))))))
          (push (nelisp-gpu--u32-bytes color) entries))))
    (apply #'concat (nreverse entries))))

(defun nelisp-gpu-frame--lut (stops)
  (unless (eq nelisp-gpu-frame--server nelisp-gpu--server-proc)
    (setq nelisp-gpu-frame--server nelisp-gpu--server-proc
          nelisp-gpu-frame--luts nil))
  (or (cdr (assoc stops nelisp-gpu-frame--luts))
      (let ((handle (nelisp-gpu-server-upload-bytes
                     (nelisp-gpu-frame--lut-bytes stops))))
        (push (cons (copy-tree stops) handle) nelisp-gpu-frame--luts)
        handle)))

(defun nelisp-gpu-frame--clip (frame x y w h)
  "Return (X Y W H SKIPPED-X SKIPPED-Y) inside FRAME, or nil when empty."
  (let ((x0 (max x 0))
        (y0 (max y 0))
        (x1 (min (+ x w) (nelisp-gpu-frame-width frame)))
        (y1 (min (+ y h) (nelisp-gpu-frame-height frame))))
    (and (> x1 x0) (> y1 y0)
         (list x0 y0 (- x1 x0) (- y1 y0) (- x0 x) (- y0 y)))))

(defun nelisp-gpu-frame--groups (n)
  (/ (+ n 63) 64))

(defun nelisp-gpu-frame-dispatches (frame command)
  "Return the dispatches of COMMAND on FRAME as (KERNEL HANDLES PUSH COUNT).
See `nelisp-gpu-frame-render' for the commands."
  (let* ((d (nelisp-gpu-frame-handle frame))
         (width (nelisp-gpu-frame-width frame))
         (height (nelisp-gpu-frame-height frame))
         (all (list 0 0 width height))
         (bits #'nelisp-gpu--f32-bits))
    (pcase command
      (`(clear ,color)
       (list (list 'frame-clear (list d) (list (* width height) color)
                   (* width height))))
      (`(rect ,x ,y ,w ,h ,color)
       (let ((c (nelisp-gpu-frame--clip frame x y w h)))
         (when c
           (cl-destructuring-bind (cx cy cw ch _ox _oy) c
             (list (list 'frame-rect (list d) (list cx cy cw ch color width)
                         (* cw ch)))))))
      (`(mask ,x ,y ,handle ,mw ,mh ,color)
       (let ((c (nelisp-gpu-frame--clip frame x y mw mh)))
         (when c
           (cl-destructuring-bind (cx cy cw ch ox oy) c
             (list (list 'frame-mask (list d handle)
                         (list cx cy cw ch color width mw ox oy)
                         (* cw ch)))))))
      (`(linear ,x0 ,y0 ,x1 ,y1 ,stops)
       (unless (and (= x0 x1) (= y0 y1))
         (list (list 'frame-linear (list d (nelisp-gpu-frame--lut stops))
                     (append all (list width)
                             (mapcar bits (list x0 y0 (- x1 x0) (- y1 y0))))
                     (* width height)))))
      (`(radial ,x0 ,y0 ,r0 ,x1 ,y1 ,r1 ,stops)
       (list (list 'frame-radial (list d (nelisp-gpu-frame--lut stops))
                   (append all (list width)
                           (mapcar bits (list x0 y0 r0 (- x1 x0) (- y1 y0)
                                              (- r1 r0))))
                   (* width height))))
      (`(picture ,source ,x ,y ,w ,h ,alpha)
       (when (eq source frame)
         (error "nelisp-gpu-frame: a frame cannot be drawn on itself"))
       (let ((c (nelisp-gpu-frame--clip frame x y w h)))
         (when c
           (cl-destructuring-bind (cx cy cw ch ox oy) c
             (list (list 'frame-picture
                         (list d (nelisp-gpu-frame-handle source))
                         (list cx cy cw ch width ox oy
                               (nelisp-gpu-frame-width source)
                               (nelisp-gpu-frame-height source) w h alpha)
                         (* cw ch)))))))
      (`(blur ,radius)
       (unless (nelisp-gpu-frame-scratch frame)
         (setf (nelisp-gpu-frame-scratch frame)
               (nelisp-gpu-server-alloc (* width height))))
       (let ((s (nelisp-gpu-frame-scratch frame))
             (total (* width height)))
         (list (list 'frame-box (list d s) (list total width 1 radius) total)
               (list 'frame-box (list s d) (list total height width radius)
                     total))))
      (_ (error "nelisp-gpu-frame: unknown command %S" command)))))

(defun nelisp-gpu-frame-batch (frame commands)
  "Return (SLOTS . DISPATCHES) drawing COMMANDS on FRAME, for a server batch."
  (let ((slots nil) (count 0) (disps nil))
    (dolist (command commands)
      (dolist (dispatch (nelisp-gpu-frame-dispatches frame command))
        (cl-destructuring-bind (kernel handles push pixels) dispatch
          (let ((indices
                 (mapcar (lambda (h)
                           (or (cdr (assq h slots))
                               (progn (push (cons h count) slots)
                                      (setq count (1+ count))
                                      (1- count))))
                         handles)))
            (push (list kernel indices push (nelisp-gpu-frame--groups pixels))
                  disps)))))
    (cons (mapcar (lambda (s) (list 'res (car s) 0)) (reverse slots))
          (nreverse disps))))

(defun nelisp-gpu-frame-render (frame commands)
  "Draw COMMANDS on FRAME in one submission.
Colours are ARGB integers.  The commands are:
  (clear COLOR)                      replace every pixel
  (rect X Y W H COLOR)               blend a rectangle
  (mask X Y HANDLE W H COLOR)        blend COLOR through a coverage mask
  (linear X0 Y0 X1 Y1 STOPS)         blend a gradient over the whole frame
  (radial X0 Y0 R0 X1 Y1 R1 STOPS)   likewise, between two circles
  (picture FRAME X Y W H ALPHA)      blend another frame, scaled to W by H
                                     (nearest pixel), ALPHA from 0 to 255
  (blur RADIUS)                      one box pass; for premultiplied or
                                     opaque pixels
STOPS is ((OFFSET . COLOR) ...) with offsets ascending from 0 to 1.  HANDLE
comes from `nelisp-gpu-frame-mask'."
  (let ((batch (nelisp-gpu-frame-batch frame commands)))
    (when (cdr batch)
      (when (> (length (cdr batch)) 8192)
        (error "nelisp-gpu-frame: more than 8192 dispatches in one frame"))
      (nelisp-gpu-server-batch (car batch) (cdr batch)))
    frame))

(provide 'nelisp-gpu-frame)
;;; nelisp-gpu-frame.el ends here
