;;; frame-bench.el --- time one frame on the GPU and in nl-canvas  -*- lexical-binding: t; -*-

;; SPDX-License-Identifier: GPL-3.0-or-later

;; NL_CANVAS_SRC: the src directory of nl-canvas.  SIZE: WIDTHxHEIGHT.
;; SIDE: gpu or cpu.

;;; Code:

(add-to-list 'load-path (expand-file-name "lisp"))
(add-to-list 'load-path (getenv "NL_CANVAS_SRC"))

(defconst frame-bench-size (split-string (or (getenv "SIZE") "800x600") "x"))
(defconst frame-bench-w (string-to-number (car frame-bench-size)))
(defconst frame-bench-h (string-to-number (car (cdr frame-bench-size))))
(defconst frame-bench-stops
  '((0.0 . #xff102080) (0.4 . #x80ff4000) (1.0 . #xe000ffc0)))

(defun frame-bench-rects ()
  (let ((list nil))
    (dotimes (i 200)
      (push (list (% (* i 137) (- frame-bench-w 100))
                  (% (* i 91) (- frame-bench-h 70))
                  (+ 20 (% (* i 11) 80)) (+ 20 (% (* i 7) 50))
                  (logior (ash (+ 60 (% (* i 41) 160)) 24)
                          (% (* i 7654321) #x1000000)))
            list))
    list))

(defun frame-bench-time (label reps function)
  (funcall function)                    ; kernels, tables, byte code
  (let ((start (float-time)))
    (dotimes (_ reps) (funcall function))
    (princ (format "%s %s %.1f ms\n" (getenv "SIZE") label
                   (/ (* 1000.0 (- (float-time) start)) reps)))))

(defun frame-bench-gpu ()
  (require 'nelisp-gpu-frame)
  (nelisp-gpu-server-start)
  (let* ((w frame-bench-w) (h frame-bench-h)
         (frame (nelisp-gpu-frame-create w h))
         (picture (nelisp-gpu-frame-create 800 600))
         (rects (mapcar (lambda (r) (cons 'rect r)) (frame-bench-rects)))
         (text nelisp-gpu--server-text))
    (nelisp-gpu-frame-render picture (list '(clear #xc0336699)))
    (dolist (case (list (list "rects200" (cons '(clear #xffffffff) rects))
                        (list "gradient"
                              (list (list 'linear 0 0 w h frame-bench-stops)))
                        (list "picture"
                              (list (list 'picture picture 0 0 800 600 180)))
                        (list "blur8" '((blur 8)))))
      (let ((name (car case))
            (commands (car (cdr case))))
        (frame-bench-time (concat "gpu-render " name) 10
                          (lambda () (nelisp-gpu-frame-render frame commands)))
        (unless text
          (frame-bench-time
           (concat "gpu-pipe " name) 5
           (lambda ()
             (nelisp-gpu-frame-render frame commands)
             (nelisp-gpu-server-read-bytes (nelisp-gpu-frame-handle frame)
                                           0 (* w h)))))
        (frame-bench-time
         (concat "gpu-file " name) 5
         (lambda ()
           (nelisp-gpu-frame-render frame commands)
           (nelisp-gpu-server-read-file (nelisp-gpu-frame-handle frame)
                                        0 (* w h))))))
    (let ((bytes (nelisp-gpu-server-read-file
                  (nelisp-gpu-frame-handle picture) 0 (* 800 600))))
      (frame-bench-time "upload-file-800x600" 3
                        (lambda () (nelisp-gpu-server-free
                                    (nelisp-gpu-server-upload-bytes-file bytes))))
      (frame-bench-time "upload-pipe-800x600" 1
                        (lambda () (nelisp-gpu-server-free
                                    (nelisp-gpu-server-upload-bytes bytes))))))
  (nelisp-gpu-server-stop))

(defun frame-bench-cpu ()
  (require 'nl-canvas)
  (when (fboundp 'nl-canvas-compile)
    (condition-case e (nl-canvas-compile)
      (error (princ (format "not compiled: %S\n" e)))))
  (let* ((w frame-bench-w) (h frame-bench-h)
         (canvas (nl-canvas-create w h "#ffffff"))
         (picture (nl-canvas-create 800 600 "#336699c0"))
         (rects (frame-bench-rects))
         (only (getenv "ONLY")))
    (dolist (case
             (list
              (list "picture"
                    (lambda ()
                      (nl-canvas-set-image-smoothing canvas nil)
                      (nl-canvas-set-global-alpha canvas (/ 180 255.0))
                      (nl-canvas-draw-image canvas picture 0 0)
                      (nl-canvas-set-global-alpha canvas 1.0)))
              (list "rects200"
                    (lambda ()
                      (nl-canvas-set-fill-style canvas "#ffffff")
                      (nl-canvas-fill-rect canvas 0 0 w h)
                      (dolist (r rects)
                        (nl-canvas-set-fill-style
                         canvas (format "#%06x%02x"
                                        (logand (nth 4 r) #xffffff)
                                        (ash (nth 4 r) -24)))
                        (nl-canvas-fill-rect canvas (nth 0 r) (nth 1 r)
                                             (nth 2 r) (nth 3 r)))))
              (list "gradient"
                    (lambda ()
                      (let ((g (nl-canvas-create-linear-gradient 0 0 w h)))
                        (dolist (s frame-bench-stops)
                          (nl-canvas-add-color-stop
                           g (car s) (format "#%06x%02x"
                                             (logand (cdr s) #xffffff)
                                             (ash (cdr s) -24))))
                        (nl-canvas-set-fill-style canvas g)
                        (nl-canvas-fill-rect canvas 0 0 w h))))
              (list "blur8"
                    (lambda ()
                      (let ((pixels (nl-canvas--canvas-pixels canvas))
                            (n (* w h)))
                        (dolist (shift '(0 8 16 24))
                          (let ((in (make-vector n 0))
                                (mid (make-vector n 0))
                                (out (make-vector n 0))
                                (i 0))
                            (while (< i n)
                              (aset in i (logand (ash (aref pixels i) (- shift))
                                                 255))
                              (setq i (1+ i)))
                            (nl-canvas--box-rows in mid w h 8 8)
                            (nl-canvas--box-columns mid out w h 8 8)
                            (setq i 0)
                            (while (< i n)
                              (aset pixels i
                                    (logior (logand (aref pixels i)
                                                    (lognot (ash 255 shift)))
                                            (ash (aref out i) shift)))
                              (setq i (1+ i))))))))))
      (when (or (not only) (equal only (car case)))
        (let ((start (float-time)))
          (funcall (car (cdr case)))
          (princ (format "%s cpu %s %.1f ms\n" (getenv "SIZE") (car case)
                         (* 1000.0 (- (float-time) start)))))))))

(condition-case e
    (if (equal (getenv "SIDE") "cpu") (frame-bench-cpu) (frame-bench-gpu))
  (error (princ (format "ERR %S\n" e))))
;;; frame-bench.el ends here
