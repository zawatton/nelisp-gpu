;;; recipe.el --- nelix recipe from manifest.el  -*- lexical-binding: t; -*-

;; SPDX-License-Identifier: GPL-3.0-or-later

(defun nl-recipe--manifest ()
  (with-temp-buffer
    (insert-file-contents (getenv "NL_MANIFEST"))
    (read (current-buffer))))

(defun nl-recipe-info ()
  "Print name, version and files of the manifest, one per line."
  (let ((m (nl-recipe--manifest)))
    (princ (format "%s\n%s\n%s\n" (plist-get m :name) (plist-get m :version)
                   (mapconcat #'identity (plist-get m :files) " ")))))

(defun nl-recipe-write ()
  "Write the recipe NL_OUT for the source NL_URL with NL_HASH."
  (let* ((m (nl-recipe--manifest))
         (name (plist-get m :name))
         (extra nil)
         (entry nil))
    (dolist (file (plist-get m :files))
      (unless (or (string-suffix-p ".el" file) (equal file "lisp"))
        (push file extra)))
    (setq entry
          (list :source (list :type 'url :url (getenv "NL_URL")
                              :sha256 (getenv "NL_HASH"))
                :dependencies (plist-get m :requires)
                :install (list :type 'build
                               :build-system 'emacs-package
                               :pname name
                               :load-paths (plist-get m :load-paths)
                               :extra-data-paths (nreverse extra)
                               :features (plist-get m :features))))
    (with-temp-file (getenv "NL_OUT")
      (let ((print-length nil) (print-level nil))
        (insert (format ";;; %s.el --- Nelix recipe made by tools/make-recipe -*- lexical-binding: t; -*-\n\n" name)
                "(require 'nelix-registry)\n\n"
                "(nelix-package\n"
                (format " :name %S\n :version %S\n" name (plist-get m :version))
                " :class 'emacs-package\n"
                " :systems\n '(")
        (insert (mapconcat (lambda (system) (prin1-to-string (cons system entry)))
                           (plist-get m :systems)
                           "\n   "))
        (insert (format "))\n\n;;; %s.el ends here\n" name))))))
