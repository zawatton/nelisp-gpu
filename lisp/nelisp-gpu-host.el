;;; nelisp-gpu-host.el --- find and build the C host programs  -*- lexical-binding: t; -*-

;; SPDX-License-Identifier: GPL-3.0-or-later

;;; Commentary:

;; `host/vkserver' and `host/vkquery' are C programs.  A checkout builds them
;; with make; an installed package ships their sources only, and
;; `nelisp-gpu-build-server' compiles them into a per-user cache directory.
;; Nothing is compiled when a library is loaded.

;;; Code:

(defconst nelisp-gpu-host--library-directory
  (file-name-directory (or load-file-name buffer-file-name
                           (expand-file-name "lisp/nelisp-gpu-host.el")))
  "Directory holding this library.")

(defconst nelisp-gpu-host--source-directory
  (expand-file-name "../host/" nelisp-gpu-host--library-directory)
  "Directory of the C sources shipped beside the Lisp directory.")

(defun nelisp-gpu-host-cache-directory ()
  "Return the per-user directory for programs built from these sources.
The name changes when a source changes, so an upgrade never runs an old
program."
  (let ((base (getenv "XDG_CACHE_HOME"))
        (text ""))
    (dolist (file '("vkserver.c" "vkfeatures.h" "vkdraw.h" "vkquery.c"))
      (let ((path (expand-file-name file nelisp-gpu-host--source-directory)))
        (when (file-exists-p path)
          (setq text (concat text (with-temp-buffer
                                    (insert-file-contents path)
                                    (buffer-string)))))))
    (expand-file-name
     (concat "nelisp-gpu/" (substring (secure-hash 'sha256 text) 0 16) "/")
     (if (and base (not (equal base "")))
         base
       (expand-file-name ".cache" (getenv "HOME"))))))

(defun nelisp-gpu-host-program (setting name)
  "Return the file name of the host program NAME.
SETTING is the value of the user variable for it.  A value other than the
default \"host/NAME\" is used as it is.  The default is looked for under
`default-directory' (a checkout), then beside this library, then in the
per-user cache; when none has it, the cache name is returned."
  (let ((default (concat "host/" name)))
    (if (not (equal setting default))
        (expand-file-name setting)
      (let ((local (expand-file-name default))
            (beside (expand-file-name name nelisp-gpu-host--source-directory)))
        (cond ((file-executable-p local) local)
              ((file-executable-p beside) beside)
              (t (expand-file-name name (nelisp-gpu-host-cache-directory))))))))

(defun nelisp-gpu-host--compile (cc name directory)
  "Compile host program NAME with CC into DIRECTORY."
  (let* ((source (expand-file-name (concat name ".c")
                                   nelisp-gpu-host--source-directory))
         (target (expand-file-name name directory))
         (partial (concat target ".new"))
         output status)
    (unless (file-exists-p source)
      (error "nelisp-gpu: C source %s is missing" source))
    (with-temp-buffer
      (setq status (call-process cc nil t nil "-O2" source "-lvulkan"
                                 "-o" partial))
      (setq output (buffer-string)))
    (unless (eql status 0)
      (if (string-match-p "vulkan/vulkan\\.h" output)
          (error "nelisp-gpu: Vulkan headers not found; install them (libvulkan-dev or vulkan-headers)")
        (error "nelisp-gpu: %s failed on %s.c: %s" cc name output)))
    (rename-file partial target t)
    target))

;;;###autoload
(defun nelisp-gpu-build-server ()
  "Compile vkserver and vkquery into the per-user cache directory.
Return the file name of vkserver.  The compiler is $CC, or cc."
  (interactive)
  (let* ((name (or (getenv "CC") "cc"))
         (cc (executable-find name))
         (directory (nelisp-gpu-host-cache-directory)))
    (unless cc
      (error "nelisp-gpu: C compiler `%s' not found; install one or set CC" name))
    (make-directory directory t)
    (nelisp-gpu-host--compile cc "vkquery" directory)
    (let ((server (nelisp-gpu-host--compile cc "vkserver" directory)))
      (message "nelisp-gpu: built %s" server)
      server)))

(provide 'nelisp-gpu-host)
;;; nelisp-gpu-host.el ends here
