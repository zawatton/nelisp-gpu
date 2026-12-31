;;; draw-shaders.el --- small hand-made modules for the drawing tests  -*- lexical-binding: t; -*-

;; SPDX-License-Identifier: GPL-3.0-or-later

;;; Code:

(require 'nelisp-gpu-spirv)

(defun draw-shaders-vertex (&optional offset)
  "Position from location 0, location 1 passed on; with OFFSET add location 2."
  (nelisp-gpu-spirv-assemble
   (append
    '((17 1) (14 0 1))
    (if offset
        '((15 0 main "main" pos ap ac av ao) (71 ao 30 2))
      '((15 0 main "main" pos ap ac av)))
    '((71 pos 11 0) (71 ap 30 0) (71 ac 30 1) (71 av 30 0)
      (19 void) (33 fnty void) (22 float 32) (23 v4 float 4)
      (32 pin 1 v4) (32 pout 3 v4)
      (59 pout pos 3) (59 pin ap 1) (59 pin ac 1) (59 pout av 3))
    (and offset '((59 pin ao 1)))
    '((54 void main 0 fnty) (248 entry) (61 v4 p ap) (61 v4 c ac))
    (and offset '((61 v4 o ao) (129 v4 q p o)))
    (list (list 62 'pos (if offset 'q 'p)))
    '((62 av c) (253) (56)))))

(defun draw-shaders-color ()
  "The varying times the uniform vec4."
  (nelisp-gpu-spirv-assemble
   '((17 1) (14 0 1) (15 4 main "main" av out) (16 main 7)
     (71 av 30 0) (71 out 30 0) (71 ub 2) (72 ub 0 35 0) (71 u 34 0) (71 u 33 0)
     (19 void) (33 fnty void) (22 float 32) (23 v4 float 4) (21 int 32 1)
     (30 ub v4) (32 pub 2 ub) (59 pub u 2) (32 puv 2 v4) (43 int zero 0)
     (32 pin 1 v4) (32 pout 3 v4) (59 pin av 1) (59 pout out 3)
     (54 void main 0 fnty) (248 entry)
     (61 v4 c av) (65 puv ptr u zero) (61 v4 t ptr) (133 v4 r c t)
     (62 out r) (253) (56))))

(defun draw-shaders-texture ()
  "Sample the texture at binding 1 at the varying's x and y."
  (nelisp-gpu-spirv-assemble
   '((17 1) (14 0 1) (15 4 main "main" av out) (16 main 7)
     (71 av 30 0) (71 out 30 0) (71 s 34 0) (71 s 33 1)
     (19 void) (33 fnty void) (22 float 32) (23 v4 float 4) (23 v2 float 2)
     (25 img float 1 0 0 0 1 0) (27 simg img) (32 ps 0 simg) (59 ps s 0)
     (32 pin 1 v4) (32 pout 3 v4) (59 pin av 1) (59 pout out 3)
     (54 void main 0 fnty) (248 entry)
     (61 v4 c av) (79 v2 uv c c 0 1) (61 simg t s) (87 v4 r t uv)
     (62 out r) (253) (56))))

(provide 'draw-shaders)
;;; draw-shaders.el ends here
