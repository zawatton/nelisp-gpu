;;; nelisp-gpu-driver.el --- choose and call a GPU driver -*- lexical-binding: t; -*-

;; SPDX-License-Identifier: GPL-3.0-or-later

;;; Commentary:

;; A driver is a name and a plist of functions.  Every driver has :probe
;; (list the cards it can serve; never signals) and :query (describe one
;; card).  The other operations are what the engine uses; a driver that
;; lacks one signals `nelisp-gpu-driver-unsupported'.
;;
;; A card description is a plist with :driver :name :vendor-id :device-id
;; :bus-id :memory-bytes :family :features :status.  Unknown values are
;; nil.  :status is `verified' only if the driver can run work on the card;
;; other values are `query-only', `generated', `unknown', `unsupported'
;; and `unavailable'.

;;; Code:

(define-error 'nelisp-gpu-driver-error "GPU driver error")
(define-error 'nelisp-gpu-driver-unsupported
  "Operation not supported by this GPU driver" 'nelisp-gpu-driver-error)

(defvar nelisp-gpu-driver nil
  "Name of the driver to use, or nil to take the first that can run.")

(defvar nelisp-gpu-driver--registry nil
  "List of (NAME . FUNCTIONS) in order of registration.")

(defvar nelisp-gpu-driver--active nil
  "The driver that `nelisp-gpu-driver-start' started, until it is stopped.")

(defun nelisp-gpu-driver-register (name &rest functions)
  "Register the driver NAME with the plist FUNCTIONS."
  (let ((old (assq name nelisp-gpu-driver--registry)))
    (if old
        (setcdr old functions)
      (setq nelisp-gpu-driver--registry
            (append nelisp-gpu-driver--registry
                    (list (cons name functions)))))
    name))

(defun nelisp-gpu-driver-names ()
  "Return the registered driver names."
  (mapcar #'car nelisp-gpu-driver--registry))

(defun nelisp-gpu-driver--functions (name)
  "Return the functions of the driver NAME."
  (let ((entry (assq name nelisp-gpu-driver--registry)))
    (unless entry
      (signal 'nelisp-gpu-driver-error (list 'no-such-driver name)))
    (cdr entry)))

(defun nelisp-gpu-driver-probe (name)
  "Return the cards the driver NAME can serve, or nil."
  (condition-case nil
      (funcall (plist-get (nelisp-gpu-driver--functions name) :probe))
    (error nil)))

(defun nelisp-gpu-driver-select ()
  "Return the name of the driver to use."
  (or nelisp-gpu-driver--active
      (and nelisp-gpu-driver
           (progn (nelisp-gpu-driver--functions nelisp-gpu-driver)
                  nelisp-gpu-driver))
      (let ((names (nelisp-gpu-driver-names))
            (found nil))
        (while (and names (not found))
          (dolist (card (nelisp-gpu-driver-probe (car names)))
            (when (eq (plist-get card :status) 'verified)
              (setq found (car names))))
          (setq names (cdr names)))
        (or found
            (signal 'nelisp-gpu-driver-error
                    (list 'no-usable-driver
                          "see (nelisp-gpu-driver-query 0 'vulkan)"))))))

(defun nelisp-gpu-driver-query (&optional index name)
  "Describe card INDEX (default 0) of the driver NAME or the selected one."
  (funcall (plist-get (nelisp-gpu-driver--functions
                       (or name (nelisp-gpu-driver-select)))
                      :query)
           (or index 0)))

(defun nelisp-gpu-driver-call (operation &rest arguments)
  "Call OPERATION of the selected driver with ARGUMENTS."
  (let* ((name (nelisp-gpu-driver-select))
         (function (plist-get (nelisp-gpu-driver--functions name) operation)))
    (unless function
      (signal 'nelisp-gpu-driver-unsupported (list name operation)))
    (apply function arguments)))

(defun nelisp-gpu-driver-start (&optional kernels)
  "Start the selected driver with the kernels KERNELS."
  (let ((name (nelisp-gpu-driver-select)))
    (prog1 (nelisp-gpu-driver-call :start kernels)
      (setq nelisp-gpu-driver--active name))))

(defun nelisp-gpu-driver-stop ()
  "Stop the selected driver."
  (unwind-protect
      (nelisp-gpu-driver-call :stop)
    (setq nelisp-gpu-driver--active nil)))

(defun nelisp-gpu-driver-upload-bytes (bytes)
  "Upload the unibyte string BYTES; return a buffer handle."
  (nelisp-gpu-driver-call :upload-bytes bytes))

(defun nelisp-gpu-driver-upload-file (path offset nbytes)
  "Upload NBYTES at OFFSET of the file PATH; return a buffer handle."
  (nelisp-gpu-driver-call :upload-file path offset nbytes))

(defun nelisp-gpu-driver-write-resident (handle vector)
  "Overwrite the buffer HANDLE with VECTOR."
  (nelisp-gpu-driver-call :write-resident handle vector))

(defun nelisp-gpu-driver-compile (slots dispatches)
  "Compile a batch; see `nelisp-gpu-server-compile'."
  (nelisp-gpu-driver-call :compile slots dispatches))

(defun nelisp-gpu-driver-run (handle output-sizes)
  "Run the compiled batch HANDLE; return its outputs."
  (nelisp-gpu-driver-call :run handle output-sizes))

(defun nelisp-gpu-driver-run-repeat (handle output-sizes count)
  "Run the compiled batch HANDLE COUNT times."
  (nelisp-gpu-driver-call :run-repeat handle output-sizes count))

(defun nelisp-gpu-driver-free (handle)
  "Free the buffer HANDLE."
  (nelisp-gpu-driver-call :free handle))

(defun nelisp-gpu-driver-free-compiled (handle)
  "Free the compiled batch HANDLE."
  (nelisp-gpu-driver-call :free-compiled handle))

(provide 'nelisp-gpu-driver)

;; The order of registration is the order of automatic selection.
(require 'nelisp-gpu-driver-vulkan)
(require 'nelisp-gpu-driver-nv)

;;; nelisp-gpu-driver.el ends here
