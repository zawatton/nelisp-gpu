;;; nv-abi-check.el --- compare the ABI tables with the headers -*- lexical-binding: t; -*-

;; NV_ABI_BIN names the compiled tools/nv-abi-check.c.

;;; Code:

(load (expand-file-name "nv-load.el" (file-name-directory load-file-name))
      nil t)
(require 'nelisp-gpu-nv-abi)

(defun nv-abi-check--expected ()
  "Return the lines the C program must print, from the Lisp tables."
  (let ((lines (list (format "string NV_VERSION_STRING %s"
                             nelisp-gpu-nv-abi-version))))
    (dolist (cell nelisp-gpu-nv-abi-constants)
      (push (format "const %s %d" (car cell) (cdr cell)) lines))
    (dolist (entry nelisp-gpu-nv-abi-structs)
      (push (format "struct %s %d" (car entry) (nth 1 entry)) lines)
      (dolist (field (cdr (cdr entry)))
        (push (format "field %s %s %d %d" (car entry) (nth 0 field)
                      (nth 1 field) (nth 2 field))
              lines)))
    lines))

(let* ((binary (getenv "NV_ABI_BIN"))
       (printed (split-string
                 (with-temp-buffer
                   (unless (eql 0 (call-process binary nil t nil))
                     (princ "nv-abi-check: the C program failed\n")
                     (kill-emacs 1))
                   (buffer-string))
                 "\n" t))
       (expected (nv-abi-check--expected))
       (bad 0))
  (dolist (line expected)
    (unless (member line printed)
      (setq bad (1+ bad))
      (princ (format "table only:   %s\n" line))))
  (dolist (line printed)
    (unless (member line expected)
      (setq bad (1+ bad))
      (princ (format "headers only: %s\n" line))))
  (princ (format "nv-abi-check: %d entries, %d differences\n"
                 (length expected) bad))
  (unless (= bad 0)
    (kill-emacs 1)))

;;; nv-abi-check.el ends here
