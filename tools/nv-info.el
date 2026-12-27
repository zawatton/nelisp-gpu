;;; nv-info.el --- print what the NVIDIA driver reports -*- lexical-binding: t; -*-

;;; Code:

(load (expand-file-name "nv-load.el" (file-name-directory load-file-name))
      nil t)
(condition-case err
    (progn (require 'nelisp-gpu-nv)
           (setq nelisp-gpu-nv-open-card-device
                 (equal (getenv "NELISP_NV_OPEN_CARD") "1"))
           (nelisp-gpu-nv-print-info))
  (error (princ (format "nv-info: %S\n" err))
         (kill-emacs 1)))

;;; nv-info.el ends here
