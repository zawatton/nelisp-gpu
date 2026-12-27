;;; nv-load.el --- load path of the NVIDIA driver tools -*- lexical-binding: t; -*-

;; NELISP_NL_FFI names the directory that holds nelisp-os-ioctl.el.
;; NELISP_NV_OPEN_CARD=1 lets the driver open /dev/nvidiaN.

;;; Code:

(add-to-list 'load-path
             (expand-file-name "../lisp" (file-name-directory load-file-name)))
(let ((directory (getenv "NELISP_NL_FFI")))
  (when (and directory (not (equal directory "")))
    (add-to-list 'load-path (expand-file-name directory))))

;;; nv-load.el ends here
