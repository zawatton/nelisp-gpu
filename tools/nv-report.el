;;; nv-report.el --- what is needed to add a card -*- lexical-binding: t; -*-

;; SPDX-License-Identifier: GPL-3.0-or-later

;; Prints what the driver reports about the NVIDIA cards, for adding one.
;; It prints no GPU UUID, host name, user name or path.  Read-only requests
;; only.  NELISP_NV_ALLOW_GENERATED=1 accepts a `generated' ABI file.

;;; Code:

(load (expand-file-name "nv-load.el" (file-name-directory load-file-name))
      nil t)
(require 'nelisp-gpu-driver)
(require 'nelisp-gpu-nv)

(defun nv-report--line (label value)
  "Print LABEL and VALUE."
  (princ (format "%-16s%s\n" label value)))

(defun nv-report--classes (&rest numbers)
  "Return NUMBERS in hexadecimal, a dash for nil."
  (mapconcat (lambda (c) (if c (format "%04x" c) "-")) numbers " "))

(defun nv-report--missing (info)
  "Return the list of things still to add or check for INFO."
  (let ((missing nil))
    (unless (plist-get info :family)
      (push (plist-get info :message) missing))
    (dolist (kind (plist-get info :missing))
      (push (format "no known %s class in the family entry" kind) missing))
    (when (eq (plist-get info :abi-status) 'generated)
      (push "ABI file is generated, not verified" missing))
    (when (plist-get info :family)
      (when (eq (plist-get info :family-status) 'generated)
        (push "family entry never ran on hardware" missing))
      (unless (plist-get info :announce-confirmed)
        (push "work submission unconfirmed" missing))
      (dolist (key '(:dot8 :fp16 :coopmat))
        (unless (plist-get (plist-get info :features) key)
          (push (format "feature %s unknown" key) missing))))
    (push "the nv driver has no channel, memory or compute support yet" missing)
    (nreverse missing)))

(defun nv-report--card (info)
  "Print the card description INFO."
  (nv-report--line "name" (plist-get info :name))
  (nv-report--line "pci id" (format "%04x:%04x" (plist-get info :vendor-id)
                                    (plist-get info :device-id)))
  (nv-report--line "architecture" (format "#x%x" (plist-get info :architecture)))
  (nv-report--line "implementation" (plist-get info :implementation))
  (nv-report--line "video memory"
                   (format "%d MiB" (/ (plist-get info :memory-bytes) 1048576)))
  (nv-report--line "BAR1"
                   (format "%d MiB" (/ (plist-get info :bar1-bytes) 1048576)))
  (nv-report--line "classes" (apply #'nv-report--classes
                                    (plist-get info :classes)))
  (nv-report--line "family"
                   (if (plist-get info :family)
                       (format "%s (%s)" (plist-get info :family)
                               (plist-get info :family-status))
                     "none"))
  (when (plist-get info :family)
    (nv-report--line "selected"
                     (format "compute, gpfifo, copy: %s; %s; %s"
                             (nv-report--classes (plist-get info :compute)
                                                 (plist-get info :gpfifo)
                                                 (plist-get info :copy))
                             (plist-get info :launch)
                             (plist-get info :announce)))
    (nv-report--line "features" (plist-get info :features)))
  (nv-report--line "status" (plist-get info :status))
  (dolist (item (nv-report--missing info))
    (nv-report--line "missing" item)))

(setq nelisp-gpu-nv-allow-generated-abi
      (equal (getenv "NELISP_NV_ALLOW_GENERATED") "1"))

(condition-case err
    (let ((version (nelisp-gpu-nv-driver-version))
          (count 0)
          (i 0))
      (nv-report--line "driver version" version)
      (condition-case refused
          (nelisp-gpu-nv-call-with-client-session
           (lambda (session)
             (setq count (length (plist-get session :cards)))
             (nv-report--line "ABI file" (plist-get session :abi-status))))
        (nelisp-gpu-nv-unverified-version
         (nv-report--line "missing"
                          "ABI file is generated: rerun with NV_ALLOW_GENERATED=1")
         (signal (car refused) (cdr refused)))
        (nelisp-gpu-nv-unsupported-version
         (nv-report--line "missing"
                          (format "no ABI file: make nv-abi NV_TAG=%s" version))
         (signal (car refused) (cdr refused))))
      (nv-report--line "cards" count)
      (while (< i count)
        (princ (format "-- card %d\n" i))
        (nv-report--card (nelisp-gpu-driver-query i 'nv))
        (setq i (1+ i))))
  (nelisp-gpu-nv-rm-error
   (nv-report--line "failed" err)
   (kill-emacs 1))
  (error
   ;; Only the error's name: its data may hold paths.
   (nv-report--line "failed" (car err))
   (kill-emacs 1)))

;;; nv-report.el ends here
