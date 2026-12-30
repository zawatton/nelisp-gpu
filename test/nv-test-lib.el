;;; nv-test-lib.el --- checks shared by the driver tests -*- lexical-binding: t; -*-

;; SPDX-License-Identifier: GPL-3.0-or-later

;;; Code:

(defvar nv-test--passed 0)
(defvar nv-test--failed 0)
(defvar nv-test--skipped 0)

(defmacro nv-test (name &rest body)
  "Run BODY as the test NAME; it passes if BODY returns non-nil."
  (declare (indent 1))
  `(let ((outcome (condition-case err (progn ,@body)
                    (error (princ (format "  error %S\n" err)) nil))))
     (if outcome
         (setq nv-test--passed (1+ nv-test--passed))
       (setq nv-test--failed (1+ nv-test--failed)))
     (princ (format "%s %s\n" (if outcome "PASS" "FAIL") ,name))))

(defun nv-test-summary ()
  "Print the counts and exit with 1 on a failure."
  (princ (format "%d passed, %d failed, %d skipped\n"
                 nv-test--passed nv-test--failed nv-test--skipped))
  (unless (= nv-test--failed 0)
    (kill-emacs 1)))

(provide 'nv-test-lib)

;;; nv-test-lib.el ends here
