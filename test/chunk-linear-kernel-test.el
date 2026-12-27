;;; chunk-linear-kernel-test.el --- one-part chunk linear kernels -*- lexical-binding: t; -*-

;; `split-to-block', `linear-int8-block-tile' and `logit-at-par' against the
;; same arithmetic on the CPU.  The tile takes 512 outputs, 8 token rows and 64
;; weight words at a time, and needs multiples of those; the sizes below are
;; multiples that are not multiples of anything larger.

(require 'cl-lib)
(require 'nelisp-gpu-server)

(defvar clk--fail 0)

(defun clk--ck (name bad)
  (princ (format "%-58s %s\n" name
                 (if (zerop bad) "PASS"
                   (setq clk--fail (1+ clk--fail))
                   (format "FAIL  %d differ" bad)))))

(defun clk--s8 (b) (if (> b 127) (- b 256) b))

(defun clk--bytes (n)
  "A string of N random int8 values in -127..127."
  (let ((s (make-string n 0)))
    (dotimes (i n) (aset s i (logand (- (random 255) 127) 255)))
    (string-to-unibyte s)))

(defun clk--scales (n)
  "N random powers of two, so that products with them are exact."
  (vconcat (cl-loop repeat n collect (expt 2.0 (- (random 3))))))

(defun clk--resident (values)
  (let ((h (nelisp-gpu-server-upload-bytes (make-string (* 4 (length values)) 0))))
    (nelisp-gpu-server-write-resident h values)
    h))

(defun clk--float (w)
  "The float32 whose bits are the word W, or nil for a NaN."
  (let ((sign (if (zerop (ash w -31)) 1 -1))
        (ex (logand (ash w -23) 255))
        (man (logand w #x7fffff)))
    (cond ((= ex 255) (and (zerop man) (* sign 1.0e+INF)))
          ((= ex 0) (* sign man (expt 2.0 -149)))
          (t (* sign (+ #x800000 man) (expt 2.0 (- ex 150)))))))

(defun clk--to-block (words rows)
  (let* ((nw (* words rows)) (nb (/ nw 8))
         (hb (clk--bytes (* 4 nw))) (lb (clk--bytes (* 4 nw)))
         (gamma (clk--scales rows))
         (hi (nelisp-gpu-server-upload-bytes hb))
         (lo (nelisp-gpu-server-upload-bytes lb))
         (g (clk--resident gamma))
         (c (nelisp-gpu-server-compile
             (list (list 'res hi nw) (list 'res lo nw) (list 'res g rows)
                   (cons 'out nw) (cons 'out nb))
             (list (list 'split-to-block '(0 1 2 3 4) (list words nb)
                         (/ (+ nb 63) 64)))))
         (outs (nelisp-gpu-server-run-compiled (car c) (cdr c)))
         (badq 0) (bads 0))
    (dotimes (blk nb)
      (let (vs (m 0.0))
        (dotimes (i 32)
          (let* ((at (+ (* blk 32) i))
                 (v (+ (clk--s8 (aref hb at)) (/ (clk--s8 (aref lb at)) 254.0))))
            (push v vs)
            (setq m (max m (abs v)))))
        (setq vs (nreverse vs))
        (unless (< (abs (- (aref (cadr outs) blk)
                           (/ (* (aref gamma (/ blk (/ words 8))) m) 127.0)))
                   1.0e-5)
          (setq bads (1+ bads)))
        (dotimes (k 8)
          (let ((w 0))
            (dotimes (e 4)
              (let* ((v (pop vs))
                     (r (if (> m 0)
                            (min 127 (floor (+ (/ (* (abs v) 127.0) m) 0.5)))
                          0)))
                (setq w (logior w (ash (logand (if (< v 0) (- r) r) 255) (* 8 e))))))
            (let ((got (aref (car outs) (+ (* blk 8) k)))
                  (want (clk--float w)))
              (unless (if want (= got want) (isnan got))
                (setq badq (1+ badq))))))))
    (nelisp-gpu-server-free-compiled (car c))
    (mapc #'nelisp-gpu-server-free (list hi lo g))
    (clk--ck (format "split-to-block %d rows of %d words" rows words)
             (+ badq bads))))

(defun clk--tile (out words rows near)
  (let* ((nw (* out words)) (nb (* rows (/ words 8)))
         (wb (clk--bytes (* 4 nw))) (qb (clk--bytes (* 4 rows words)))
         (sc (clk--scales nb))
         (bias (vconcat (cl-loop repeat out collect (float (- (random 9) 4)))))
         (beta (clk--scales out))
         (handles (list (nelisp-gpu-server-upload-bytes qb) (clk--resident sc)
                        (nelisp-gpu-server-upload-bytes wb) (clk--resident bias)
                        (clk--resident beta)))
         (sizes (list (* rows words) nb nw out out))
         (c (nelisp-gpu-server-compile
             (append (cl-mapcar (lambda (h n) (list 'res h n)) handles sizes)
                     (list (cons 'out (* rows out))))
             (list (list 'linear-int8-block-tile '(0 1 2 3 4 5)
                         (list out words near) (* (/ out 512) (/ rows 8))))))
         (y (car (nelisp-gpu-server-run-compiled (car c) (cdr c))))
         (bad 0))
    ;; Every 37th output and the last: word G of row O of W is at
    ;; (O/32)*32*WORDS + G*32 + O%32.
    (dolist (o (cons (1- out) (number-sequence 0 (1- out) 37)))
      (dotimes (r rows)
        (let ((acc 0.0))
          (dotimes (blk (/ words 8))
            (let ((a 0))
              (dotimes (k 8)
                (let* ((g (+ (* blk 8) k))
                       (u (* 4 (+ (* (/ o 32) 32 words) (* g 32) (% o 32))))
                       (v (* 4 (+ (* r words) g))))
                  (dotimes (e 4)
                    (setq a (+ a (* (clk--s8 (aref wb (+ u e)))
                                    (clk--s8 (aref qb (+ v e)))))))))
              (setq acc (+ acc (* (aref sc (+ (* r (/ words 8)) blk)) a)))))
          (unless (< (abs (- (aref y (+ (* r out) o))
                             (+ (aref bias o) (* (aref beta o) acc))))
                     ;; float32 rounding of the sum over blocks
                     (+ 1.0e-6 (* 1.0e-6 (abs acc))))
            (setq bad (1+ bad))))))
    (nelisp-gpu-server-free-compiled (car c))
    (mapc #'nelisp-gpu-server-free handles)
    (clk--ck (format "block tile %d x %d words, %d rows, near %d"
                     out words rows near)
             bad)))

(defun clk--logit (n)
  (let* ((lg (vconcat (cl-loop repeat n collect (/ (- (random 4001) 2000) 100.0))))
         (tg (random n))
         (h (list (clk--resident lg) (clk--resident (vector (float tg)))))
         (c (nelisp-gpu-server-compile
             (list (list 'res (car h) n) (list 'res (cadr h) 1) (cons 'out 3))
             (list (list 'logit-at-par '(0 1 2) (list n) 1))))
         (e (car (nelisp-gpu-server-run-compiled (car c) (cdr c))))
         (mx (seq-max lg))
         (z (cl-loop for v across lg sum (exp (- v mx)))))
    (nelisp-gpu-server-free-compiled (car c))
    (mapc #'nelisp-gpu-server-free h)
    (clk--ck (format "logit-at-par over %d logits" n)
             (if (and (< (abs (- (aref e 0) (aref lg tg))) 1.0e-5)
                      (< (abs (- (aref e 1) mx)) 1.0e-5)
                      (< (abs (- (aref e 2) z)) (* 1.0e-4 z)))
                 0 1))))

(if (not (ignore-errors (nelisp-gpu-server-start) (nelisp-gpu-server-up-p)))
    (princ "SKIP: the GPU server would not start (no Vulkan device?)\n")
  (unwind-protect
      (progn
        (random "chunk-linear")
        (clk--to-block 40 3)
        (clk--to-block 192 5)
        (clk--tile 512 64 8 1)
        (clk--tile 1536 192 24 1)
        (clk--tile 1536 192 24 3)
        (clk--logit 1000)
        (clk--logit 151936))
    (nelisp-gpu-server-stop))
  (princ (format "\n%d failure(s)\n" clk--fail))
  (kill-emacs (if (zerop clk--fail) 0 1)))
;;; chunk-linear-kernel-test.el ends here
