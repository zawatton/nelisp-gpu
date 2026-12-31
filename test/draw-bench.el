;;; draw-bench.el --- time triangles on the GPU server  -*- lexical-binding: t; -*-

;; SPDX-License-Identifier: GPL-3.0-or-later

;;; Code:

(add-to-list 'load-path (expand-file-name "lisp"))
(add-to-list 'load-path (expand-file-name "test"))
(require 'nelisp-gpu-draw)
(require 'draw-shaders)

(defun draw-bench-ms (name n thunk)
  (funcall thunk)
  (let ((start (float-time)))
    (dotimes (_ n) (funcall thunk))
    (princ (format "%-34s %.2f ms\n" name (/ (* 1000 (- (float-time) start)) n)))))

(defun draw-bench-buffer (numbers)
  (nelisp-gpu-server-upload-bytes-file
   (nelisp-gpu--floats-bytes (list (apply #'vector numbers)))))

(unwind-protect
    (let* ((img (nelisp-gpu-draw-image 800 600))
           (vs (draw-shaders-vertex))
           (keys (list :bindings '((32))
                       :attributes '((0 0 float4 0) (1 0 float4 16))))
           (flat (apply #'nelisp-gpu-draw-pipeline vs (draw-shaders-color) keys))
           (tex-p (apply #'nelisp-gpu-draw-pipeline vs (draw-shaders-texture)
                         :topology 'triangle-strip keys))
           (white (nelisp-gpu--floats-bytes (list (vector 1.0 1.0 1.0 1.0))))
           (vertices nil)
           (tex (nelisp-gpu-draw-image 256 256 :kind 'texture))
           (smp (nelisp-gpu-draw-sampler :min 'linear :mag 'linear)))
      (dotimes (i 5000)
        (let ((x (- (* 0.0196 (% i 100)) 0.99))
              (y (- (* 0.039 (/ i 100)) 0.99)))
          (dolist (v (list (list x y) (list (+ x 0.018) y) (list x (+ y 0.035))))
            (setq vertices (nconc (list 0.0 (car v) 1.0 0.5 1.0 0.0
                                        (cadr v) (car v))
                                  vertices)))))
      ;; Each group above is reversed: x y z w then colour.
      (let ((many (list :pipeline flat :uniform white :count 15000
                        :buffers (list (cons (draw-bench-buffer (nreverse vertices))
                                             0))))
            (quad (list :pipeline tex-p :count 4
                        :textures (list (list 0 tex smp))
                        :buffers (list (cons (draw-bench-buffer
                                              (list -1.0 -1.0 0.0 1.0 0.0 0.0 0.0 0.0
                                                    1.0 -1.0 0.0 1.0 1.0 0.0 0.0 0.0
                                                    -1.0 1.0 0.0 1.0 0.0 1.0 0.0 0.0
                                                    1.0 1.0 0.0 1.0 1.0 1.0 0.0 0.0))
                                             0)))))
        (nelisp-gpu-draw-write tex (string-to-unibyte (make-string (* 256 256 4) 100)) 0 0 256 256)
        (dolist (case (list (list "5000 triangles" many)
                            (list "textured quad" quad)))
          (let ((draws (list (cadr case))))
            (draw-bench-ms (concat (car case) ", draw") 20
                           (lambda () (nelisp-gpu-draw-batch
                                       img draws :clear-color '(0 0 0 1))))
            (draw-bench-ms (concat (car case) ", draw and read") 20
                           (lambda ()
                             (nelisp-gpu-draw-batch img draws
                                                    :clear-color '(0 0 0 1))
                             (nelisp-gpu-draw-read img :argb t)))))))
  (nelisp-gpu-server-stop))
(when noninteractive (kill-emacs 0))
