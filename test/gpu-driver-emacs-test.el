;;; gpu-driver-emacs-test.el --- the driver interface in GNU Emacs -*- lexical-binding: t; -*-

;; SPDX-License-Identifier: GPL-3.0-or-later

;; One tiny batch on the Vulkan device, compared with the CPU.  Run with
;; `make gpu-driver-test'.

;;; Code:

(add-to-list 'load-path (file-name-directory load-file-name))
(require 'nelisp-gpu-driver)
(require 'nv-test-lib)

(nv-test "the nv driver reports itself unavailable in Emacs"
  (and (null (nelisp-gpu-driver-probe 'nv))
       (eq (plist-get (nelisp-gpu-driver-query 0 'nv) :status) 'unavailable)))

(nv-test "the vulkan device meets every requirement"
  (let ((info (nelisp-gpu-driver-query 0 'vulkan)))
    (princ (format "  device %s\n" (plist-get info :name)))
    (and (eq (plist-get info :status) 'verified)
         (null (plist-get info :missing)))))

(nv-test "vulkan is selected"
  (eq (nelisp-gpu-driver-select) 'vulkan))

(nv-test "a device that misses a requirement is named"
  (equal (nelisp-gpu-driver-vulkan--missing
          '(("api" . "4198400") ("compute-queue" . "1")
            ("max-workgroup-size-x" . "1024")
            ("max-workgroup-invocations" . "128")
            ("push-constant-bytes" . "128") ("storage-buffers" . "16")
            ("shared-memory-bytes" . "32768")))
         '(("max-workgroup-invocations" 512 128))))

(nv-test "a vulkan batch equals the CPU"
  (let* ((n 256)
         (a (make-vector n 0.0))
         (b (make-vector n 0.0))
         (same t))
    (dotimes (i n)
      (aset a i (float i))
      (aset b i (float (* 2 i))))
    (nelisp-gpu-driver-start '(add2))
    (unwind-protect
        (let* ((compiled (nelisp-gpu-driver-compile
                          (list (cons 'in a) (cons 'in b) (cons 'out n))
                          (list (list 'add2 '(0 1 2) (list n)
                                      (/ (+ n 63) 64)))))
               (out (car (nelisp-gpu-driver-run (car compiled)
                                                (cdr compiled)))))
          (nelisp-gpu-driver-free-compiled (car compiled))
          (dotimes (i n)
            (unless (= (aref out i) (+ (aref a i) (aref b i)))
              (setq same nil)))
          same)
      (nelisp-gpu-driver-stop))))

(nv-test-summary)

;;; gpu-driver-emacs-test.el ends here
