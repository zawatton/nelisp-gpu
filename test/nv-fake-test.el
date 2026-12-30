;;; nv-fake-test.el --- the query code against invented machines -*- lexical-binding: t; -*-

;; SPDX-License-Identifier: GPL-3.0-or-later

;; No GPU is touched.  Run with `make nv-test'.

;;; Code:

(load (expand-file-name "../tools/nv-load.el"
                        (file-name-directory load-file-name))
      nil t)
(add-to-list 'load-path (file-name-directory load-file-name))
(require 'nelisp-gpu-driver)
(require 'nelisp-gpu-nv)
(require 'nv-fake-kernel)
(require 'nv-test-lib)

;; Recorded from the GTX 1060 (driver 550.163.01), class list shortened.
(defconst nv-fake-pascal
  (list :device-id #x1c03 :arch #x130 :implementation 6
        :name "NVIDIA GeForce GTX 1060 6GB"
        :vram (* 6144 1048576) :bar1 (* 256 1048576)
        :classes '(#x0070 #xc06f #xc0b5 #xc1b5 #xc1c0)))

;; INVENTED: what an RTX 3090 might report.  The classes are those OGKM
;; lists for GA102; no such card was queried.
(defconst nv-fake-ampere
  (list :device-id #x2204 :arch #x170 :implementation 2
        :name "INVENTED RTX 3090"
        :vram (* 24576 1048576) :bar1 (* 256 1048576)
        :classes '(#xc56f #xc6c0 #xc7b5 #xc7c0)))

;; INVENTED: an architecture no family entry has.
(defconst nv-fake-unknown
  (list :device-id #x0001 :arch #x1f0 :implementation 0
        :name "INVENTED unknown card"
        :vram (* 8192 1048576) :bar1 (* 256 1048576)
        :classes '(#xf06f #xf0c0)))

(defun nv-fake-machine (version &rest cards)
  (list :version version :cards cards))

(defun nv-fake-refusal (function)
  "Return the error symbol FUNCTION signals, or nil."
  (condition-case err
      (progn (funcall function) nil)
    (error (car err))))

(nv-test "Pascal is matched by architecture and class list"
  (nv-fake-with-machine (nv-fake-machine "550.163.01" nv-fake-pascal)
    (let ((info (nelisp-gpu-driver-query 0 'nv)))
      (and (eq (plist-get info :family) 'pascal)
           (eql (plist-get info :compute) #xc1c0)
           (eql (plist-get info :gpfifo) #xc06f)
           (eq (plist-get info :announce) 'gpput)
           (eq (plist-get info :status) 'query-only)
           (eql (plist-get info :memory-bytes) (* 6144 1048576))
           (nv-fake-clean-p)))))

(nv-test "Ampere prefers compute B and the doorbell"
  (nv-fake-with-machine (nv-fake-machine "550.163.01" nv-fake-ampere)
    (let ((info (nelisp-gpu-driver-query 0 'nv)))
      (and (eq (plist-get info :family) 'ampere)
           (eql (plist-get info :compute) #xc7c0)
           (eql (plist-get info :copy) #xc7b5)
           (eq (plist-get info :announce) 'doorbell)
           (null (plist-get info :missing))
           (nv-fake-clean-p)))))

(nv-test "an unknown architecture gives no family and a message"
  (nv-fake-with-machine (nv-fake-machine "550.163.01" nv-fake-unknown)
    (let ((info (nelisp-gpu-driver-query 0 'nv)))
      (and (null (plist-get info :family))
           (string-match-p "#x1f0" (plist-get info :message))
           (eq (plist-get info :status) 'unknown)
           (nv-fake-clean-p)))))

(nv-test "a missing class is named"
  (equal (plist-get (nelisp-gpu-driver-nv-family #x130 '(#xc06f #xc0b5))
                    :missing)
         '(compute)))

(nv-test "two cards are listed and each is queried"
  (nv-fake-with-machine
      (nv-fake-machine "550.163.01" nv-fake-pascal nv-fake-ampere)
    (and (= (length (nelisp-gpu-driver-probe 'nv)) 2)
         (eq (plist-get (nelisp-gpu-driver-query 0 'nv) :family) 'pascal)
         (eq (plist-get (nelisp-gpu-driver-query 1 'nv) :family) 'ampere)
         (nv-fake-clean-p))))

(nv-test "a machine with no card"
  (nv-fake-with-machine (nv-fake-machine "550.163.01")
    (and (null (nelisp-gpu-driver-probe 'nv))
         (eq (nv-fake-refusal (lambda () (nelisp-gpu-driver-query 0 'nv)))
             'nelisp-gpu-nv-error)
         (nv-fake-clean-p))))

(nv-test "an unknown driver version is refused"
  (nv-fake-with-machine (nv-fake-machine "999.1" nv-fake-pascal)
    (and (null (nelisp-gpu-driver-probe 'nv))
         (eq (nv-fake-refusal (lambda () (nelisp-gpu-nv-query)))
             'nelisp-gpu-nv-unsupported-version)
         (nv-fake-clean-p))))

(nv-test "a generated ABI needs the opt-in and then works"
  (nv-fake-with-machine (nv-fake-machine "580.196.11" nv-fake-ampere)
    (and (eq (nv-fake-refusal (lambda () (nelisp-gpu-nv-query)))
             'nelisp-gpu-nv-unverified-version)
         (let* ((nelisp-gpu-nv-allow-generated-abi t)
                (info (nelisp-gpu-driver-query 0 'nv)))
           (and (eq (plist-get info :status) 'generated)
                (eq (plist-get info :family) 'ampere)
                (equal (plist-get info :classes) '(#xc56f #xc6c0 #xc7b5 #xc7c0))
                (eql (plist-get info :memory-bytes) (* 24576 1048576))))
         (nv-fake-clean-p))))

(nv-test "without the card node the device is refused and nothing leaks"
  (nv-fake-with-machine (nv-fake-machine "550.163.01" nv-fake-pascal)
    (let ((nelisp-gpu-nv-open-card-device nil))
      (and (eq (nv-fake-refusal (lambda () (nelisp-gpu-nv-query)))
               'nelisp-gpu-nv-rm-error)
           (nv-fake-clean-p)))))

(nv-test "every data file agrees with the bootstrap values"
  (let ((ok t)
        (count 0))
    (dolist (file (directory-files nelisp-gpu-nv-abi-directory))
      (when (string-match "\\`\\(.*\\)\\.el\\'" file)
        (setq count (1+ count))
        (let ((abi (nelisp-gpu-nv-abi-load (match-string 1 file))))
          (dolist (c (nth 2 nelisp-gpu-nv-abi-bootstrap))
            (unless (eql (cdr (assq (car c) (nth 2 abi))) (cdr c))
              (setq ok nil)))
          (dolist (s (nth 3 nelisp-gpu-nv-abi-bootstrap))
            (unless (equal (assq (car s) (nth 3 abi)) s)
              (setq ok nil))))))
    (and ok (= count 2))))

(nv-test "the nv driver has no run operation"
  (let ((nelisp-gpu-driver 'nv))
    (eq (nv-fake-refusal (lambda () (nelisp-gpu-driver-run 0 nil)))
        'nelisp-gpu-driver-unsupported)))

(nv-test-summary)

;;; nv-fake-test.el ends here
