;;; nelisp-gpu-driver-vulkan.el --- the Vulkan server as a driver -*- lexical-binding: t; -*-

;; SPDX-License-Identifier: GPL-3.0-or-later

;;; Commentary:

;; Wrappers over `nelisp-gpu-server', which runs host/vkserver.  The server
;; picks the device (the first discrete GPU, or NELISP_GPU_DEVICE).
;; host/vkquery applies the same rule and reports that device without
;; creating it; the query compares the report with what the kernels and the
;; server require.  Here `verified' means that no requirement is missing.

;;; Code:

(require 'nelisp-gpu-driver)
(require 'nelisp-gpu-host)

(defvar nelisp-gpu-server-bin)

(defvar nelisp-gpu-vulkan-query-bin "host/vkquery"
  "The program that describes the Vulkan device the server would use.")

(defconst nelisp-gpu-vulkan-requirements
  '(("api" . 4198400)                   ; Vulkan 1.1, VK_MAKE_VERSION
    ("compute-queue" . 1)
    ("max-workgroup-size-x" . 512)
    ("max-workgroup-invocations" . 512)
    ("push-constant-bytes" . 24)
    ("storage-buffers" . 8)
    ("shared-memory-bytes" . 17984))
  "Smallest values the server and the kernels of the default list need.
vkserver.c asks for Vulkan 1.1; the rest was read from the SPIR-V 1.0 of
those kernels.  Buffer sizes depend on the model and are not listed.
Kernels with the DotProduct capability (the dp4a ones) also need
VK_KHR_shader_integer_dot_product and its feature, which is optional.")

(defun nelisp-gpu-driver-vulkan--present-p ()
  "Return non-nil if the server binary is there."
  (file-executable-p
   (nelisp-gpu-host-program (if (boundp 'nelisp-gpu-server-bin)
                                nelisp-gpu-server-bin
                              "host/vkserver")
                            "vkserver")))

(defun nelisp-gpu-driver-vulkan--device ()
  "Return the output of vkquery as an alist, or nil."
  (let ((program (nelisp-gpu-host-program nelisp-gpu-vulkan-query-bin
                                          "vkquery")))
    (when (file-executable-p program)
      (with-temp-buffer
        (when (eql 0 (call-process program nil t nil))
          (mapcar (lambda (line)
                    (let ((space (string-match " " line)))
                      (cons (substring line 0 space)
                            (substring line (1+ space)))))
                  (split-string (buffer-string) "\n" t)))))))

(defun nelisp-gpu-driver-vulkan--number (device key)
  "Return the number of KEY in DEVICE, 0 if absent."
  (string-to-number (or (cdr (assoc key device)) "0")))

(defun nelisp-gpu-driver-vulkan--missing (device)
  "Return the requirements DEVICE does not meet, as (NAME NEEDED HAS)."
  (let ((missing nil))
    (dolist (need nelisp-gpu-vulkan-requirements)
      (let ((has (nelisp-gpu-driver-vulkan--number device (car need))))
        (when (< has (cdr need))
          (push (list (car need) (cdr need) has) missing))))
    (nreverse missing)))

(defun nelisp-gpu-driver-vulkan--card ()
  "Describe the device the server would use."
  (let* ((device (nelisp-gpu-driver-vulkan--device))
         (missing (and device (nelisp-gpu-driver-vulkan--missing device)))
         (flag (lambda (key)
                 (cond ((not device) nil)
                       ((> (nelisp-gpu-driver-vulkan--number device key) 0) t)
                       (t 'no)))))
    (list :driver 'vulkan
          :name (cdr (assoc "name" device))
          :vendor-id (and device (nelisp-gpu-driver-vulkan--number
                                  device "vendor-id"))
          :device-id (and device (nelisp-gpu-driver-vulkan--number
                                  device "device-id"))
          :bus-id nil
          :memory-bytes (and device (nelisp-gpu-driver-vulkan--number
                                     device "device-local-bytes"))
          :family nil
          :features (and device
                         (list :dot8 (funcall flag "dot8-accelerated")
                               :fp16 (funcall flag "float16")
                               :coopmat (funcall flag "cooperative-matrix")
                               :dot-kernels (funcall flag "integer-dot")))
          :status (cond ((not (nelisp-gpu-driver-vulkan--present-p))
                         'unavailable)
                        ((not device) 'unavailable)
                        (missing 'unsupported)
                        (t 'verified))
          :missing missing
          :message (cond ((not (nelisp-gpu-driver-vulkan--present-p))
                          "host/vkserver is not built: make server, or M-x nelisp-gpu-build-server")
                         ((not device)
                          "host/vkquery is not built or found no device")
                         (missing
                          (format "the device misses %S" missing))))))

(defmacro nelisp-gpu-driver-vulkan--wrap (function)
  "Return a function that loads the server library and calls FUNCTION."
  `(lambda (&rest arguments)
     (require 'nelisp-gpu-server)
     (apply #',function arguments)))

(nelisp-gpu-driver-register
 'vulkan
 :probe (lambda ()
          (let ((card (nelisp-gpu-driver-vulkan--card)))
            (and (not (eq (plist-get card :status) 'unavailable))
                 (list card))))
 :query (lambda (index)
          (unless (= index 0)
            (signal 'nelisp-gpu-driver-error (list 'no-card index)))
          (nelisp-gpu-driver-vulkan--card))
 :start (lambda (&optional kernels)
          (let ((card (nelisp-gpu-driver-vulkan--card)))
            (when (eq (plist-get card :status) 'unsupported)
              (signal 'nelisp-gpu-driver-error
                      (list (plist-get card :message)))))
          (require 'nelisp-gpu-server)
          (nelisp-gpu-server-start kernels))
 :stop (nelisp-gpu-driver-vulkan--wrap nelisp-gpu-server-stop)
 :upload-bytes (nelisp-gpu-driver-vulkan--wrap nelisp-gpu-server-upload-bytes)
 :upload-file (nelisp-gpu-driver-vulkan--wrap nelisp-gpu-server-upload-file)
 :write-resident (nelisp-gpu-driver-vulkan--wrap
                  nelisp-gpu-server-write-resident)
 :compile (nelisp-gpu-driver-vulkan--wrap nelisp-gpu-server-compile)
 :run (nelisp-gpu-driver-vulkan--wrap nelisp-gpu-server-run-compiled)
 :run-repeat (nelisp-gpu-driver-vulkan--wrap nelisp-gpu-server-run-repeat)
 :free (nelisp-gpu-driver-vulkan--wrap nelisp-gpu-server-free)
 :free-compiled (nelisp-gpu-driver-vulkan--wrap
                 nelisp-gpu-server-free-compiled))

(declare-function nelisp-gpu-server-start "nelisp-gpu-server" (&optional kernels))

(provide 'nelisp-gpu-driver-vulkan)

;;; nelisp-gpu-driver-vulkan.el ends here
