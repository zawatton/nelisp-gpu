;;; nelisp-gpu-driver-nv.el --- the NVIDIA driver, queries only -*- lexical-binding: t; -*-

;; SPDX-License-Identifier: GPL-3.0-or-later

;;; Commentary:

;; `nelisp-gpu-nv' as a driver.  It has :probe and :query and nothing that
;; runs work, so no card is ever `verified' and the driver is never chosen
;; automatically.  It runs on NeLisp only; elsewhere the probe is empty and
;; the query says `unavailable'.

;;; Code:

(require 'nelisp-gpu-driver)
(require 'nelisp-gpu-nv-families)

(declare-function nelisp-gpu-nv-query "nelisp-gpu-nv" (&optional index))
(declare-function nelisp-gpu-nv-call-with-client-session "nelisp-gpu-nv"
                  (function &optional index))
(declare-function nelisp-gpu-nv-bus-id "nelisp-gpu-nv" (card))

(defun nelisp-gpu-driver-nv-available-p ()
  "Return non-nil if the NVIDIA library can be loaded here."
  (and (fboundp 'syscall-direct)
       (condition-case nil
           (progn (require 'nelisp-gpu-nv) t)
         (error nil))))

(defun nelisp-gpu-driver-nv--first (preferences classes)
  "Return the first of PREFERENCES that is in CLASSES."
  (let ((found nil))
    (while (and preferences (not found))
      (when (memq (car preferences) classes)
        (setq found (car preferences)))
      (setq preferences (cdr preferences)))
    found))

(defun nelisp-gpu-driver-nv-family (architecture classes)
  "Match the card with ARCHITECTURE and class list CLASSES.
Return a plist; :family is nil for an unknown architecture and :message
says what to do.  :missing names the kinds of class without a match."
  (let ((families nelisp-gpu-nv-families)
        (family nil))
    (while (and families (not family))
      (when (memq architecture (plist-get (car families) :architectures))
        (setq family (car families)))
      (setq families (cdr families)))
    (if (not family)
        (list :family nil
              :message (format "unknown architecture #x%x: add a family to lisp/nelisp-gpu-nv-families.el"
                               architecture))
      (let* ((compute (nelisp-gpu-driver-nv--first
                       (mapcar #'car (plist-get family :compute)) classes))
             (gpfifo (nelisp-gpu-driver-nv--first
                      (plist-get family :gpfifo) classes))
             (copy (nelisp-gpu-driver-nv--first
                    (plist-get family :copy) classes))
             (missing (append (unless compute '(compute))
                              (unless gpfifo '(gpfifo))
                              (unless copy '(copy)))))
        (list :family (plist-get family :name)
              :family-status (plist-get family :status)
              :compute compute
              :launch (cdr (assq compute (plist-get family :compute)))
              :gpfifo gpfifo :copy copy :missing missing
              :announce (plist-get family :announce)
              :announce-confirmed (plist-get family :announce-confirmed)
              :features (plist-get family :features)
              :message (and missing
                            (format "%s: the card lists no known %s class"
                                    (plist-get family :name) missing)))))))

(defun nelisp-gpu-driver-nv--describe (info)
  "Turn the result INFO of `nelisp-gpu-nv-query' into a card description."
  (let* ((card (plist-get info :card))
         (match (nelisp-gpu-driver-nv-family (plist-get info :architecture)
                                             (plist-get info :classes))))
    (append
     (list :driver 'nv
           :name (plist-get info :name)
           :vendor-id (plist-get card :vendor-id)
           :device-id (plist-get card :device-id)
           :bus-id (nelisp-gpu-nv-bus-id card)
           :memory-bytes (plist-get info :vram-bytes)
           :status (cond ((or (not (plist-get match :family))
                              (plist-get match :missing))
                          'unknown)
                         ((eq (plist-get info :abi-status) 'verified)
                          'query-only)
                         (t 'generated))
           :driver-version (plist-get info :version)
           :abi-status (plist-get info :abi-status)
           :architecture (plist-get info :architecture)
           :implementation (plist-get info :implementation)
           :classes (plist-get info :classes)
           :bar1-bytes (plist-get info :bar1-bytes))
     match)))

(defun nelisp-gpu-driver-nv--probe ()
  "List the NVIDIA cards, without allocating a device."
  (and (nelisp-gpu-driver-nv-available-p)
       (condition-case nil
           (nelisp-gpu-nv-call-with-client-session
            (lambda (session)
              (mapcar (lambda (card)
                        (list :driver 'nv :name nil
                              :vendor-id (plist-get card :vendor-id)
                              :device-id (plist-get card :device-id)
                              :bus-id (nelisp-gpu-nv-bus-id card)
                              :memory-bytes nil :family nil :features nil
                              :status 'query-only))
                      (plist-get session :cards))))
         (error nil))))

(defun nelisp-gpu-driver-nv--query (index)
  "Describe NVIDIA card INDEX."
  (if (nelisp-gpu-driver-nv-available-p)
      (nelisp-gpu-driver-nv--describe (nelisp-gpu-nv-query index))
    (list :driver 'nv :name nil :vendor-id nil :device-id nil :bus-id nil
          :memory-bytes nil :family nil :features nil :status 'unavailable
          :message "needs NeLisp on Linux x86-64 with nelisp-os-ioctl")))

(nelisp-gpu-driver-register 'nv
                            :probe #'nelisp-gpu-driver-nv--probe
                            :query #'nelisp-gpu-driver-nv--query)

(provide 'nelisp-gpu-driver-nv)

;;; nelisp-gpu-driver-nv.el ends here
