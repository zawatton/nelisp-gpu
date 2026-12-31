;;; spirv-val.el --- validate every generated kernel  -*- lexical-binding: t; -*-

;; SPDX-License-Identifier: GPL-3.0-or-later

;; Run through "make spirv-val".  SPIRV_VAL names the validator and SPIRV_OUT
;; the directory the kernels are written to.
(require 'nelisp-gpu-kernels)
(require 'nelisp-gpu-frame)        ; adds its kernels

(let* ((name (or (getenv "SPIRV_VAL") "spirv-val"))
       (val (executable-find name))
       (dir (expand-file-name (or (getenv "SPIRV_OUT") "kernels/spirv-val")))
       (seen nil)
       (bad 0))
  (unless val
    (message "spirv-val: validator %S not found; install spirv-tools or set SPIRV_VAL" name)
    (kill-emacs 2))
  (make-directory dir t)
  (dolist (k nelisp-gpu-kernels)
    (unless (memq (car k) seen)
      (push (car k) seen)
      (let ((file (expand-file-name (format "%s.spv" (car k)) dir)))
        (condition-case err
            (progn
              (nelisp-gpu-write-kernel (car k) file)
              (with-temp-buffer
                (unless (eq 0 (call-process val nil t nil "--target-env" "vulkan1.1" file))
                  (setq bad (1+ bad))
                  (message "FAIL %s: %s" (car k)
                           (car (split-string (buffer-string) "\n" t))))))
          (error (setq bad (1+ bad))
                 (message "FAIL %s: %S" (car k) err))))))
  (message "spirv-val: %d kernels checked, %d failed" (length seen) bad)
  (kill-emacs (if (and seen (= bad 0)) 0 1)))
