;;; frame-test.el --- GPU drawing against nl-canvas  -*- lexical-binding: t; -*-

;; SPDX-License-Identifier: GPL-3.0-or-later

;; NL_CANVAS_SRC must name the src directory of nl-canvas.

;;; Code:

(add-to-list 'load-path (expand-file-name "lisp"))
(add-to-list 'load-path (or (getenv "NL_CANVAS_SRC")
                            (error "Set NL_CANVAS_SRC to nl-canvas/src")))
(require 'nelisp-gpu-frame)
(require 'nl-canvas)

(defvar frame-test-failures 0)
(defconst frame-test-w 101)
(defconst frame-test-h 67)

(defun frame-test-check (name ok &optional detail)
  (unless ok (setq frame-test-failures (1+ frame-test-failures)))
  (princ (format "%s %s %s\n" (if ok "ok  " "FAIL") name (or detail ""))))

(defun frame-test-css (argb)
  (format "#%06x%02x" (logand argb #xffffff) (ash argb -24)))

(defun frame-test-argb (rgba)
  (logior (ash rgba -8) (ash (logand rgba 255) 24)))

(defun frame-test-diff (bytes pixels)
  "Largest channel difference between BGRA BYTES and RGBA PIXELS."
  (let ((worst (if (= (length bytes) (* 4 (length pixels))) 0 256)))
    (dotimes (i (length pixels) worst)
      (let ((p (frame-test-argb (aref pixels i))))
        (dotimes (c 4)
          (setq worst (max worst (abs (- (aref bytes (+ (* 4 i) c))
                                         (logand (ash p (* -8 c)) 255))))))))))

(defun frame-test-bytes (pixels)
  (apply #'unibyte-string
         (cl-loop for p across pixels
                  for q = (frame-test-argb p)
                  append (list (logand q 255) (logand (ash q -8) 255)
                               (logand (ash q -16) 255) (ash q -24)))))

(defun frame-test-rects (n)
  (cl-loop for i below n collect
           (list (- (% (* i 37) 110) 5) (- (% (* i 23) 75) 4)
                 (+ 3 (% (* i 11) 40)) (+ 2 (% (* i 7) 29))
                 (logior (ash (+ 20 (% (* i 41) 236)) 24)
                         (% (* i 7654321) #x1000000)))))

(defun frame-test-scene (name commands draw &optional tolerance)
  "Render COMMANDS and compare with what DRAW does on a canvas."
  (let ((frame (nelisp-gpu-frame-create frame-test-w frame-test-h))
        (canvas (nl-canvas-create frame-test-w frame-test-h)))
    (nelisp-gpu-frame-render frame commands)
    (funcall draw canvas)
    (let ((diff (frame-test-diff (nelisp-gpu-frame-bytes frame)
                                 (nl-canvas--canvas-pixels canvas))))
      (frame-test-check name (<= diff (or tolerance 1)) (format "diff %d" diff)))
    (nelisp-gpu-frame-free frame)
    canvas))

(defun frame-test-fill (canvas color x y w h)
  (nl-canvas-set-fill-style canvas (frame-test-css color))
  (nl-canvas-fill-rect canvas x y w h))

(defun frame-test-gradient (canvas gradient stops)
  (dolist (s stops)
    (nl-canvas-add-color-stop gradient (car s) (frame-test-css (cdr s))))
  (nl-canvas-set-fill-style canvas gradient)
  (nl-canvas-fill-rect canvas 0 0 frame-test-w frame-test-h))

(defun frame-test-run ()
  (let* ((rects (frame-test-rects 40))
         (rect-commands (mapcar (lambda (r) (cons 'rect r)) rects))
         (draw-rects (lambda (canvas)
                       (dolist (r rects)
                         (apply #'frame-test-fill canvas (nth 4 r)
                                (butlast r)))))
         (stops '((0.0 . #xff102080) (0.4 . #x80ff4000) (1.0 . #xe000ffc0)))
         (under '(rect 0 0 60 67 #xff4060a0)))
    (frame-test-scene "rects on transparent" rect-commands draw-rects)
    (frame-test-scene "clear and rects" (cons '(clear #xffeeddcc) rect-commands)
                      (lambda (c)
                        (frame-test-fill c #xffeeddcc 0 0 frame-test-w frame-test-h)
                        (funcall draw-rects c)))
    ;; Negative control: a colour off by 3 must be seen.
    (let ((frame (nelisp-gpu-frame-create frame-test-w frame-test-h))
          (canvas (nl-canvas-create frame-test-w frame-test-h)))
      (nelisp-gpu-frame-render frame '((clear #xff808080)))
      (frame-test-fill canvas #xff808380 0 0 frame-test-w frame-test-h)
      (frame-test-check "negative control"
                        (= 3 (frame-test-diff (nelisp-gpu-frame-bytes frame)
                                              (nl-canvas--canvas-pixels canvas))))
      (nelisp-gpu-frame-free frame))
    (frame-test-scene "linear" (list under (list 'linear 3 5 90 60 stops))
                      (lambda (c)
                        (frame-test-fill c #xff4060a0 0 0 60 67)
                        (frame-test-gradient
                         c (nl-canvas-create-linear-gradient 3 5 90 60) stops)))
    (frame-test-scene "radial"
                      (list under (list 'radial 40 30 4 55 35 50 stops))
                      (lambda (c)
                        (frame-test-fill c #xff4060a0 0 0 60 67)
                        (frame-test-gradient
                         c (nl-canvas-create-radial-gradient 40 30 4 55 35 50)
                         stops)))
    ;; A triangle: nl-canvas rasterises the coverage, the GPU blends it.
    (let* ((w frame-test-w) (h frame-test-h)
           (mask (make-string (* w h) 0))
           (white (nl-canvas-create w h)))
      (setq mask (string-to-unibyte mask))
      (cl-flet ((triangle (c color)
                  (nl-canvas-set-fill-style c (frame-test-css color))
                  (nl-canvas-begin-path c)
                  (nl-canvas-move-to c 5.3 4.7)
                  (nl-canvas-line-to c 95.6 20.2)
                  (nl-canvas-line-to c 30.1 63.9)
                  (nl-canvas-close-path c)
                  (nl-canvas-fill c)))
        (triangle white #xffffffff)
        (dotimes (i (* w h))
          (aset mask i (logand (aref (nl-canvas--canvas-pixels white) i) 255)))
        (let ((handle (nelisp-gpu-frame-mask mask)))
          (frame-test-scene "triangle mask"
                            (list under (list 'mask 0 0 handle w h #xb0ff8020))
                            (lambda (c)
                              (frame-test-fill c #xff4060a0 0 0 60 67)
                              (triangle c #xb0ff8020)))
          (frame-test-scene "clipped mask"
                            (list (list 'mask -7 9 handle w h #xffff8020))
                            (lambda (c)
                              (dotimes (y h)
                                (dotimes (x w)
                                  (let ((mx (+ x 7)) (my (- y 9)))
                                    (when (and (< mx w) (>= my 0))
                                      (let ((m (aref mask (+ (* my w) mx))))
                                        (when (> m 0)
                                          (aset (nl-canvas--canvas-pixels c)
                                                (+ (* y w) x)
                                                (logior #xff802000 m))))))))))
          (nelisp-gpu-server-free handle))))
    (let* ((image (nl-canvas-create 37 29))
           (source nil))
      (dolist (r (frame-test-rects 25))
        (apply #'frame-test-fill image (nth 4 r) (butlast r)))
      (setq source (nelisp-gpu-frame-from-bytes
                    37 29 (frame-test-bytes (nl-canvas--canvas-pixels image))))
      (dolist (at '((11 7 37 29) (-9 -5 80 50) (60 40 74 58)))
        (frame-test-scene
         (format "picture %S" at)
         (list under (append (list 'picture source) at '(180)))
         (lambda (c)
           (frame-test-fill c #xff4060a0 0 0 60 67)
           (nl-canvas-set-image-smoothing c nil)
           (nl-canvas-set-global-alpha c (/ 180 255.0))
           (apply #'nl-canvas-draw-image c image at))))
      (nelisp-gpu-frame-free source))
    ;; One box pass, per channel, with the passes of nl-canvas.
    (dolist (radius '(1 8))
      (let ((canvas (nl-canvas-create frame-test-w frame-test-h)))
        (frame-test-fill canvas #xff203040 0 0 frame-test-w frame-test-h)
        (funcall draw-rects canvas)
        (let ((pixels (nl-canvas--canvas-pixels canvas))
              (n (* frame-test-w frame-test-h)))
          (dolist (shift '(0 8 16 24))
            (let ((in (make-vector n 0))
                  (mid (make-vector n 0))
                  (out (make-vector n 0)))
              (dotimes (i n)
                (aset in i (logand (ash (aref pixels i) (- shift)) 255)))
              (nl-canvas--box-rows in mid frame-test-w frame-test-h radius radius)
              (nl-canvas--box-columns mid out frame-test-w frame-test-h
                                      radius radius)
              (dotimes (i n)
                (aset pixels i (logior (logand (aref pixels i)
                                               (lognot (ash 255 shift)))
                                       (ash (aref out i) shift)))))))
        (frame-test-scene
         (format "blur %d" radius)
         (append '((clear #xff203040)) rect-commands (list (list 'blur radius)))
         (lambda (c)
           (dotimes (i (length (nl-canvas--canvas-pixels c)))
             (aset (nl-canvas--canvas-pixels c) i
                   (aref (nl-canvas--canvas-pixels canvas) i))))))))
  ;; Raw reading: the three ways agree, bad ranges are refused, files go away.
  (let* ((bytes (apply #'unibyte-string
                       (cl-loop for i below 4096 collect (% (* i 7) 256))))
         (handle (nelisp-gpu-server-upload-bytes bytes))
         (piped (nelisp-gpu-server-read-bytes handle 3 1000))
         (filed (nelisp-gpu-server-read-file handle 3 1000))
         (path (nelisp-gpu-server-shm-file "read")))
    (frame-test-check "read bytes" (equal piped (substring bytes 12 4012)))
    (frame-test-check "read file" (equal filed piped))
    (frame-test-check "file mode" (= (logand (file-modes path) #o777) #o600))
    (frame-test-check "range refused"
                      (condition-case nil
                          (progn (nelisp-gpu-server-read-bytes handle 1000 25) nil)
                        (error t)))
    (frame-test-check "overflow refused"
                      (condition-case nil
                          (progn (nelisp-gpu-server-read-bytes
                                  handle #xffffffff 2)
                                 nil)
                        (error t)))
    (let ((link (nelisp-gpu-server-shm-file "link")))
      (make-symbolic-link path link)
      (frame-test-check "link refused"
                        (condition-case nil
                            (progn (nelisp-gpu-server-write-file handle 0 4 link)
                                   nil)
                          (error t))))
    (nelisp-gpu-server-stop)
    (frame-test-check "files removed" (not (file-exists-p (file-name-directory path))))))

;; The text replies used where process output cannot carry bytes.
(defun frame-test-text ()
  (let ((nelisp-gpu-server-text-status t))
    (nelisp-gpu-server-start))
  (let ((frame (nelisp-gpu-frame-create 9 5)))
    (nelisp-gpu-frame-render frame '((clear #xff0a80ff)))
    (frame-test-check
     "text status"
     (equal (nelisp-gpu-frame-bytes frame)
            (apply #'concat (make-list 45 (unibyte-string 255 128 10 255)))))
    (frame-test-check "text status refuses the pipe"
                      (condition-case nil
                          (progn (nelisp-gpu-server-read-bytes
                                  (nelisp-gpu-frame-handle frame) 0 45)
                                 nil)
                        (error t)))))

(unwind-protect
    (progn (nelisp-gpu-server-start)
           (frame-test-run)
           (frame-test-text))
  (nelisp-gpu-server-stop))
(kill-emacs (if (= frame-test-failures 0) 0 1))
;;; frame-test.el ends here
