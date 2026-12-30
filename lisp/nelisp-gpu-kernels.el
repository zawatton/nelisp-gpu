;;; nelisp-gpu-kernels.el --- standard GPU kernels written in the elisp DSL  -*- lexical-binding: t; -*-

;; SPDX-License-Identifier: GPL-3.0-or-later

;; A small registry of compute kernels expressed in the nelisp-gpu
;; s-expression DSL (see nelisp-gpu-compile.el).  Each is compiled to
;; SPIR-V and runs on the GPU via the reference hosts.

;;; Code:

(require 'nelisp-gpu-compile)

(defconst nelisp-gpu-kernels
  '((vadd
     . (:buffers (A B C) :push (n) :local-size 64
        :body ((declare i :uint (gid-x))
               (when (< i n)
                 (store (aref C i) (+ (aref A i) (aref B i)))))))
    (matmul
     . (:buffers (A B C) :push (M K N) :local-size 64
        :body ((declare idx :uint (gid-x))
               (when (< idx (* M N))
                 (declare row :uint (/ idx N))
                 (declare col :uint (% idx N))
                 (declare acc :float 0.0)
                 (for (k 0 K)
                   (set acc (+ acc (* (aref A (+ (* row K) k))
                                      (aref B (+ (* k N) col))))))
                 (store (aref C idx) acc)))))
    (softmax
     . (:buffers (A C) :push (M N) :local-size 64
        :body ((declare idx :uint (gid-x))
               (when (< idx M)
                 (declare base :uint (* idx N))
                 (declare m :float (aref A base))
                 (for (j 0 N)
                   (declare v :float (aref A (+ base j)))
                   (when (> v m) (set m v)))
                 (declare s :float 0.0)
                 (for (j2 0 N)
                   (set s (+ s (exp (- (aref A (+ base j2)) m)))))
                 (for (j3 0 N)
                   (store (aref C (+ base j3))
                          (/ (exp (- (aref A (+ base j3)) m)) s)))))))
    (gelu
     . (:buffers (A C) :push (n) :local-size 64
        :body ((declare i :uint (gid-x))
               (when (< i n)
                 (declare x :float (aref A i))
                 (declare inner :float
                          (* 0.7978845608 (+ x (* 0.044715 (* x (* x x))))))
                 (declare e :float (exp (* 2.0 inner)))
                 (declare th :float (/ (- e 1.0) (+ e 1.0)))
                 (store (aref C i) (* 0.5 (* x (+ 1.0 th))))))))
    (layernorm
     . (:buffers (A C) :push (M N) :local-size 64
        :body ((declare idx :uint (gid-x))
               (when (< idx M)
                 (declare base :uint (* idx N))
                 (declare nf :float (float N))
                 (declare mean :float 0.0)
                 (for (j 0 N) (set mean (+ mean (aref A (+ base j)))))
                 (set mean (/ mean nf))
                 (declare var :float 0.0)
                 (for (j2 0 N)
                   (declare d :float (- (aref A (+ base j2)) mean))
                   (set var (+ var (* d d))))
                 (set var (/ var nf))
                 (declare inv :float (/ 1.0 (sqrt (+ var 0.00001))))
                 (for (j3 0 N)
                   (store (aref C (+ base j3))
                          (* (- (aref A (+ base j3)) mean) inv)))))))
    (linear
     . (:buffers (X W B C) :push (M IN OUT) :local-size 64
        :body ((declare idx :uint (gid-x))
               (when (< idx (* M OUT))
                 (declare row :uint (/ idx OUT))
                 (declare o :uint (% idx OUT))
                 (declare acc :float (aref B o))
                 (for (k 0 IN)
                   (set acc (+ acc (* (aref X (+ (* row IN) k))
                                      (aref W (+ (* o IN) k))))))
                 (store (aref C idx) acc)))))
    (matmul-tiled
     . (:buffers (A B C) :push (M K N) :local-size (16 16)
        :shared ((As 256) (Bs 256))
        :body ((declare lr :uint (lid-y))
               (declare lc :uint (lid-x))
               (declare tilesx :uint (/ (+ N 15) 16))
               (declare trow :uint (/ (wgid-x) tilesx))
               (declare tcol :uint (% (wgid-x) tilesx))
               (declare row :uint (+ (* trow 16) lr))
               (declare col :uint (+ (* tcol 16) lc))
               (declare acc :float 0.0)
               (declare nt :uint (/ (+ K 15) 16))
               (for (tt 0 nt)
                 (declare ak :uint (+ (* tt 16) lc))
                 (declare bk :uint (+ (* tt 16) lr))
                 (store-shared As (+ (* lr 16) lc) 0.0)
                 (when (< row M) (when (< ak K)
                   (store-shared As (+ (* lr 16) lc) (aref A (+ (* row K) ak)))))
                 (store-shared Bs (+ (* lr 16) lc) 0.0)
                 (when (< bk K) (when (< col N)
                   (store-shared Bs (+ (* lr 16) lc) (aref B (+ (* bk N) col)))))
                 (barrier)
                 (set acc (+ acc (+ (* (aref-shared As (+ (* lr 16) 0)) (aref-shared Bs (+ (* 0 16) lc))) (+ (* (aref-shared As (+ (* lr 16) 1)) (aref-shared Bs (+ (* 1 16) lc))) (+ (* (aref-shared As (+ (* lr 16) 2)) (aref-shared Bs (+ (* 2 16) lc))) (+ (* (aref-shared As (+ (* lr 16) 3)) (aref-shared Bs (+ (* 3 16) lc))) (+ (* (aref-shared As (+ (* lr 16) 4)) (aref-shared Bs (+ (* 4 16) lc))) (+ (* (aref-shared As (+ (* lr 16) 5)) (aref-shared Bs (+ (* 5 16) lc))) (+ (* (aref-shared As (+ (* lr 16) 6)) (aref-shared Bs (+ (* 6 16) lc))) (+ (* (aref-shared As (+ (* lr 16) 7)) (aref-shared Bs (+ (* 7 16) lc))) (+ (* (aref-shared As (+ (* lr 16) 8)) (aref-shared Bs (+ (* 8 16) lc))) (+ (* (aref-shared As (+ (* lr 16) 9)) (aref-shared Bs (+ (* 9 16) lc))) (+ (* (aref-shared As (+ (* lr 16) 10)) (aref-shared Bs (+ (* 10 16) lc))) (+ (* (aref-shared As (+ (* lr 16) 11)) (aref-shared Bs (+ (* 11 16) lc))) (+ (* (aref-shared As (+ (* lr 16) 12)) (aref-shared Bs (+ (* 12 16) lc))) (+ (* (aref-shared As (+ (* lr 16) 13)) (aref-shared Bs (+ (* 13 16) lc))) (+ (* (aref-shared As (+ (* lr 16) 14)) (aref-shared Bs (+ (* 14 16) lc))) (* (aref-shared As (+ (* lr 16) 15)) (aref-shared Bs (+ (* 15 16) lc))))))))))))))))))))
                 (barrier))
               (when (< row M) (when (< col N)
                 (store (aref C (+ (* row N) col)) acc)))))))
  "Alist of NAME -> kernel spec plist.")

;; --- cached decode of an int8 model, one token per submit -------------------
;; int8x4 rows interleaved by 32: word G of row O is at
;; (O/32)*32*WORDS + G*32 + O%32.  A subgroup, one row per thread, then reads
;; 32 adjacent words at a time; row by row, each of its loads used 4 bytes of a
;; 32-byte sector, and the head ran 3.7 times slower (4.1 against 1.1 ms).
(push (cons 'interleave-rows
            '(:buffers (W P) :push (rows words) :local-size 64
              :body ((declare o :uint (gid-x))
                     (when (< o rows)
                       (declare to :uint (+ (* (/ o 32) (* 32 words)) (% o 32)))
                       (for (g 0 words)
                         (store (aref P (+ to (* g 32)))
                                (aref W (+ (* o words) g))))))))
      nelisp-gpu-kernels)
;; Embedding row TOK[0] of an int8x4 table: W is rows x WORDS packed lanes
;; interleaved by BLOCK rows (1 is row-major), S the per-row scale.
(push (cons 'embed-row-int8
            '(:buffers (TOK W S C) :push (dim words block) :local-size 64
              :body ((declare idx :uint (gid-x))
                     (when (< idx dim)
                       (declare tk :uint (uint (aref TOK 0)))
                       (declare at :uint (+ (* (/ tk block) (* block words))
                                            (+ (* (/ idx 4) block) (% tk block))))
                       (declare u :uint (bitcast-u (aref W at)))
                       (declare v :int (bitcast-i (<< u (- 24 (* (% idx 4) 8)))))
                       (store (aref C idx) (* (float (>>s v 24)) (aref S tk)))))))
      nelisp-gpu-kernels)

;; `rope-half' for a single position read from POS[0] at run time.
(push (cons 'rope-half-pos
            '(:buffers (X POS Y) :push (nheads hd rbase) :local-size 64
              :body ((declare idx :uint (gid-x))
                     (declare half :uint (/ hd 2))
                     (when (< idx (* nheads half))
                       (declare m :uint (% idx half))
                       (declare b0 :uint (* (/ idx half) hd))
                       (declare ex :float (/ (* 2.0 (float m)) (float hd)))
                       (declare theta :float (/ (aref POS 0) (pow (bitcast-f rbase) ex)))
                       (declare c :float (cos theta))
                       (declare s :float (sin theta))
                       (declare a0 :float (aref X (+ b0 m)))
                       (declare a1 :float (aref X (+ b0 (+ m half))))
                       (store (aref Y (+ b0 m)) (- (* a0 c) (* a1 s)))
                       (store (aref Y (+ b0 (+ m half))) (+ (* a1 c) (* a0 s)))))))
      nelisp-gpu-kernels)
(push (cons 'rope-half-append
            '(:buffers (X POS Y) :push (nheads hd rbase cols) :local-size 64
              :body ((declare idx :uint (gid-x))
                     (declare half :uint (/ hd 2))
                     ;; Y is a cache: write the row of this position.
                     (declare at :uint (* (uint (aref POS 0)) cols))
                     (when (< idx (* nheads half))
                       (declare m :uint (% idx half))
                       (declare b0 :uint (* (/ idx half) hd))
                       (declare ex :float (/ (* 2.0 (float m)) (float hd)))
                       (declare theta :float (/ (aref POS 0) (pow (bitcast-f rbase) ex)))
                       (declare c :float (cos theta))
                       (declare s :float (sin theta))
                       (declare a0 :float (aref X (+ b0 m)))
                       (declare a1 :float (aref X (+ b0 (+ m half))))
                       (store (aref Y (+ at (+ b0 m))) (- (* a0 c) (* a1 s)))
                       (store (aref Y (+ at (+ b0 (+ m half)))) (+ (* a1 c) (* a0 s)))))))
      nelisp-gpu-kernels)

;; Single-query GQA over a KV cache (MAXSEQ x KVHEADS*HD), head-dim independent
;; of the model width.  Scores: one thread per (head, key).
(push (cons 'decode-gqa-scores
            '(:buffers (Q CK POS S) :push (heads kvheads hd maxseq) :local-size 64
              :body ((declare idx :uint (gid-x))
                     (when (< idx (* heads maxseq))
                       (declare h :uint (/ idx maxseq))
                       (declare j :uint (% idx maxseq))
                       (when (<= j (uint (aref POS 0)))
                         (declare qb :uint (* h hd))
                         (declare kb :uint (+ (* j (* kvheads hd))
                                              (* (/ h (/ heads kvheads)) hd)))
                         (declare acc :float 0.0)
                         (for (t 0 hd)
                           (set acc (+ acc (* (aref Q (+ qb t)) (aref CK (+ kb t))))))
                         (store (aref S idx) (/ acc (sqrt (float hd)))))))))
      nelisp-gpu-kernels)
;; One thread per head.
(push (cons 'decode-gqa-softmax
            '(:buffers (S POS P) :push (heads maxseq) :local-size 64
              :body ((declare h :uint (gid-x))
                     (when (< h heads)
                       (declare len :uint (+ (uint (aref POS 0)) 1))
                       (declare base :uint (* h maxseq))
                       (declare mx :float -1.0e30)
                       (for (j 0 len)
                         (declare v :float (aref S (+ base j)))
                         (when (> v mx) (set mx v)))
                       (declare z :float 0.0)
                       (for (j2 0 len)
                         (set z (+ z (exp (- (aref S (+ base j2)) mx)))))
                       (for (j3 0 len)
                         (store (aref P (+ base j3))
                                (/ (exp (- (aref S (+ base j3)) mx)) z)))))))
      nelisp-gpu-kernels)
;; One thread per (head, t).
(push (cons 'decode-gqa-context
            '(:buffers (P CV POS C) :push (heads kvheads hd maxseq) :local-size 64
              :body ((declare idx :uint (gid-x))
                     (when (< idx (* heads hd))
                       (declare h :uint (/ idx hd))
                       (declare t :uint (% idx hd))
                       (declare len :uint (+ (uint (aref POS 0)) 1))
                       (declare kvdim :uint (* kvheads hd))
                       (declare off :uint (+ (* (/ h (/ heads kvheads)) hd) t))
                       (declare acc :float 0.0)
                       (for (j 0 len)
                         (set acc (+ acc (* (aref P (+ (* h maxseq) j))
                                            (aref CV (+ (* j kvdim) off))))))
                       (store (aref C idx) acc)))))
      nelisp-gpu-kernels)

;; `pack-act-rows' for one long row, in parallel.  It walks a whole row on one
;; thread, which at one token is most of a step.  The same rounding, so the
;; same bytes.  First the maximum magnitude of each CHUNK elements...
(push (cons 'amax-chunks
            '(:buffers (X M) :push (cols chunk) :local-size 64
              :body ((declare c :uint (gid-x))
                     (when (< (* c chunk) cols)
                       (declare hi :uint (+ (* c chunk) chunk))
                       (when (> hi cols) (set hi cols))
                       (declare amax :float 0.0)
                       (for (j (* c chunk) hi)
                         (declare v :float (aref X j))
                         (when (< v 0.0) (set v (- 0.0 v)))
                         (when (> v amax) (set amax v)))
                       (store (aref M c) amax)))))
      nelisp-gpu-kernels)
;; ...then one thread per packed word.
(push (cons 'pack-act-par
            '(:buffers (X M XQ GAMMA) :push (cols ng nchunk) :local-size 64
              :body ((declare w :uint (gid-x))
                     (when (< w ng)
                       (declare amax :float 0.0)
                       (for (i 0 nchunk)
                         (when (> (aref M i) amax) (set amax (aref M i))))
                       (declare gamma :float (/ amax 127.0))
                       (when (= w 0) (store (aref GAMMA 0) gamma))
                       (declare word :uint 0)
                       (for (l 0 4)
                         (declare c :uint (+ (* w 4) l))
                         (declare q :float 0.0)
                         (when (< c cols)
                           (when (> gamma 0.0) (set q (/ (aref X c) gamma))))
                         (declare aq :float q)
                         (when (< q 0.0) (set aq (- 0.0 q)))
                         (declare ri :uint (uint (+ aq 0.5)))
                         (when (> ri 127) (set ri 127))
                         (when (< q 0.0) (set ri (% (- 256 ri) 256)))
                         (set word (bor word (<< ri (* l 8)))))
                       (store (aref XQ w) (bitcast-f word))))))
      nelisp-gpu-kernels)
;; The same with a second byte holding the rounding residual in 254ths, so a
;; DP4A head sees about fifteen bits of activation: x ~ gamma (hi + lo/254).
(push (cons 'pack-split-par
            '(:buffers (X M HI LO GAMMA) :push (cols ng nchunk) :local-size 64
              :body ((declare w :uint (gid-x))
                     (when (< w ng)
                       (declare amax :float 0.0)
                       (for (i 0 nchunk)
                         (when (> (aref M i) amax) (set amax (aref M i))))
                       (declare gamma :float (/ amax 127.0))
                       (when (= w 0) (store (aref GAMMA 0) gamma))
                       (declare hw :uint 0)
                       (declare lw :uint 0)
                       (for (l 0 4)
                         (declare c :uint (+ (* w 4) l))
                         (declare q :float 0.0)
                         (when (< c cols)
                           (when (> gamma 0.0) (set q (/ (aref X c) gamma))))
                         (declare aq :float q)
                         (when (< q 0.0) (set aq (- 0.0 q)))
                         (declare ri :uint (uint (+ aq 0.5)))
                         (when (> ri 127) (set ri 127))
                         (declare res :float (* (- aq (float ri)) 254.0))
                         (declare ar :float res)
                         (when (< res 0.0) (set ar (- 0.0 res)))
                         (declare li :uint (uint (+ ar 0.5)))
                         (when (> li 127) (set li 127))
                         ;; the residual's sign is relative to the magnitude
                         (declare neg :uint 0)
                         (when (< q 0.0) (set neg 1))
                         (declare lneg :uint neg)
                         (when (< res 0.0) (set lneg (- 1 neg)))
                         (when (= neg 1) (set ri (% (- 256 ri) 256)))
                         (when (= lneg 1) (set li (% (- 256 li) 256)))
                         (set hw (bor hw (<< ri (* l 8))))
                         (set lw (bor lw (<< li (* l 8)))))
                       (store (aref HI w) (bitcast-f hw))
                       (store (aref LO w) (bitcast-f lw))))))
      nelisp-gpu-kernels)
;; Norm (or an addition, or `silu-mul') and split packing of one vector in
;; one dispatch (a barrier inside a
;; workgroup is much cheaper than one between dispatches).  Thread LID owns
;; packed words LID, LID+256, ...
(defun nelisp-gpu--vector-split-spec (normp &optional pre)
  "Kernel packing a vector as `pack-split-par' does, in a single workgroup.
With NORMP the vector is first RMSNorm'ed as by `norm-sums' and `norm-apply'
\(sums of 32 squares, then their sum) into Y; COLS is then at most 4096.
PRE `add' first writes X = X0 + X1 as `add2' does; PRE `silu' first writes
X = silu(A) * B as `silu-mul' does.  A thread only reads back its own words."
  (let* ((val (if normp '(* (* (aref X c) scale) (aref G c)) '(aref X c)))
         (first (pcase pre
                  ('add '(store (aref X i) (+ (aref X0 i) (aref X1 i))))
                  ('silu '(store (aref X i)
                                 (* (* (aref X0 i)
                                       (/ 1.0 (+ 1.0 (exp (- 0.0 (aref X0 i))))))
                                    (aref X1 i))))))
         (words (lambda (&rest body)
                  `(for (r 0 (/ (+ ng 255) 256))
                     (declare w :uint (+ lid (* r 256)))
                     (when (< w ng) ,@body)))))
    (list
     :buffers (append (and pre '(X0 X1))
                      (if normp '(X G Y HI LO GAMMA) '(X HI LO GAMMA)))
     :push '(cols) :local-size 256
     :shared (if normp '((SQ 4096) (S 128) (A 256) (B 16)) '((A 256) (B 16)))
     :body
     `((declare lid :uint (lid-x))
       (declare ng :uint (/ cols 4))
       ,@(when pre
           (list (funcall words
                          `(for (p 0 4)
                             (declare i :uint (+ (* w 4) p))
                             ,first))))
       ,@(when normp
           `(,(funcall words
                       '(for (l 0 4)
                          (declare i :uint (+ (* w 4) l))
                          (declare t0 :float (aref X i))
                          (store-shared SQ i t0)))
             (barrier)
             (when (< (* lid 32) cols)
               (declare cs :float 0.0)
               ;; Accumulate as `norm-sums' does, so that the device may
               ;; contract the same multiply and add.
               (for (j (* lid 32) (+ (* lid 32) 32))
                 (declare v :float (aref-shared SQ j))
                 (set cs (+ cs (* v v))))
               (store-shared S lid cs))
             (barrier)
             (declare ss :float 0.0)
             (for (k 0 (/ cols 32)) (set ss (+ ss (aref-shared S k))))
             (declare scale :float
                      (/ 1.0 (sqrt (+ (/ ss (float cols)) 0.000001))))))
       (declare m :float 0.0)
       ,(funcall words
                 `(for (e 0 4)
                    (declare c :uint (+ (* w 4) e))
                    (declare y :float ,val)
                    ,@(when normp '((store (aref Y c) y)))
                    (when (< y 0.0) (set y (- 0.0 y)))
                    (when (> y m) (set m y))))
       (store-shared A lid m)
       (barrier)
       (when (< lid 16)
         (declare bm :float 0.0)
         (for (n (* lid 16) (+ (* lid 16) 16))
           (when (> (aref-shared A n) bm) (set bm (aref-shared A n))))
         (store-shared B lid bm))
       (barrier)
       (declare amax :float 0.0)
       (for (h 0 16)
         (when (> (aref-shared B h) amax) (set amax (aref-shared B h))))
       (declare gamma :float (/ amax 127.0))
       (when (= lid 0) (store (aref GAMMA 0) gamma))
       ,(funcall words
                 `(declare hw :uint 0)
                 `(declare lw :uint 0)
                 `(set hw 0)
                 `(set lw 0)
                 `(for (l2 0 4)
                    (declare c2 :uint (+ (* w 4) l2))
                    (declare q :float 0.0)
                    (when (> gamma 0.0)
                      (set q (/ ,(if normp '(aref Y c2) '(aref X c2)) gamma)))
                    (declare aq :float q)
                    (when (< q 0.0) (set aq (- 0.0 q)))
                    (declare ri :uint (uint (+ aq 0.5)))
                    (when (> ri 127) (set ri 127))
                    (declare res :float (* (- aq (float ri)) 254.0))
                    (declare ar :float res)
                    (when (< res 0.0) (set ar (- 0.0 res)))
                    (declare li :uint (uint (+ ar 0.5)))
                    (when (> li 127) (set li 127))
                    ;; the residual's sign is relative to the magnitude
                    (declare neg :uint 0)
                    (set neg 0)
                    (when (< q 0.0) (set neg 1))
                    (declare lneg :uint neg)
                    (set lneg neg)
                    (when (< res 0.0) (set lneg (- 1 neg)))
                    (when (= neg 1) (set ri (% (- 256 ri) 256)))
                    (when (= lneg 1) (set li (% (- 256 li) 256)))
                    (set hw (bor hw (<< ri (* l2 8))))
                    (set lw (bor lw (<< li (* l2 8)))))
                 `(store (aref HI w) (bitcast-f hw))
                 `(store (aref LO w) (bitcast-f lw)))))))
;; The same for a batch, one workgroup per row: dispatch ROWS groups.  Every
;; vector buffer holds ROWS vectors and GAMMA one scale per row; G is shared.
(defun nelisp-gpu--row-offsets (form)
  "FORM with its vector references moved to the row of the workgroup."
  (pcase form
    (`(aref ,(and buf (or 'X 'X0 'X1 'Y)) ,i)
     `(aref ,buf (+ rb ,(nelisp-gpu--row-offsets i))))
    (`(aref ,(and buf (or 'HI 'LO)) ,i)
     `(aref ,buf (+ wb ,(nelisp-gpu--row-offsets i))))
    (`(aref GAMMA ,_) '(aref GAMMA (wgid-x)))
    ((pred consp) (cons (nelisp-gpu--row-offsets (car form))
                        (nelisp-gpu--row-offsets (cdr form))))
    (_ form)))
(defun nelisp-gpu--row-split-spec (normp &optional pre)
  "The batched form of `nelisp-gpu--vector-split-spec'."
  (let* ((spec (nelisp-gpu--vector-split-spec normp pre))
         (body (plist-get spec :body)))
    (plist-put spec :body
               (append '((declare rb :uint (* (wgid-x) cols))
                         (declare wb :uint (* (wgid-x) (/ cols 4))))
                       (nelisp-gpu--row-offsets body)))))
(push (cons 'pack-split-each (nelisp-gpu--row-split-spec nil))
      nelisp-gpu-kernels)
(push (cons 'norm-pack-split-each (nelisp-gpu--row-split-spec t))
      nelisp-gpu-kernels)
(push (cons 'add-norm-pack-split-each (nelisp-gpu--row-split-spec t 'add))
      nelisp-gpu-kernels)
(push (cons 'silu-pack-split-each (nelisp-gpu--row-split-spec nil 'silu))
      nelisp-gpu-kernels)
(push (cons 'pack-split-one (nelisp-gpu--vector-split-spec nil))
      nelisp-gpu-kernels)
(push (cons 'norm-pack-split (nelisp-gpu--vector-split-spec t))
      nelisp-gpu-kernels)
(push (cons 'add-norm-pack-split (nelisp-gpu--vector-split-spec t 'add))
      nelisp-gpu-kernels)
(push (cons 'silu-pack-split (nelisp-gpu--vector-split-spec nil 'silu))
      nelisp-gpu-kernels)
;; `norm-sums' and `norm-apply' of TOTAL/N rows of length N <= 256, one
;; workgroup per row.
(push (cons 'norm-rows
            '(:buffers (X G Y) :push (total n chunk) :local-size 256
              :shared ((SQ 256) (S 256))
              :body ((declare lid :uint (lid-x))
                     (declare first :uint (* (wgid-x) n))
                     (when (< lid n)
                       (declare t0 :float (aref X (+ first lid)))
                       (store-shared SQ lid (* t0 t0)))
                     (barrier)
                     (when (< (* lid chunk) n)
                       (declare cs :float 0.0)
                       (for (j (* lid chunk) (+ (* lid chunk) chunk))
                         (set cs (+ cs (aref-shared SQ j))))
                       (store-shared S lid cs))
                     (barrier)
                     (when (< lid n)
                       (declare ss :float 0.0)
                       (for (k 0 (/ n chunk)) (set ss (+ ss (aref-shared S k))))
                       (store (aref Y (+ first lid))
                              (* (* (aref X (+ first lid))
                                    (/ 1.0 (sqrt (+ (/ ss (float n)) 0.000001))))
                                 (aref G lid)))))))
      nelisp-gpu-kernels)

;; Linears of int8x4 rows for the other representations of the activation:
;; Y[o] = BIAS[o] + BETA[o] * (row o of W) . x.  Split, as `pack-split-par',
;; with W interleaved by `interleave-rows'.  Sixteen subgroups of a workgroup
;; share 32 rows, each summing its own columns: with one thread per row a
;; matrix with few rows left most of the device idle (3072 -> 1024: 0.078 ->
;; 0.029 ms).  The partial sums are integers, so the result does not depend on
;; the split.  Dispatch ceil(OUT/32) groups.
(push (cons 'linear-int8-split-cols
            '(:buffers (HI LO GAMMA W BIAS BETA Y) :push (out words) :local-size 512
              :shared ((SH 512) (SL 512))
              :body ((declare lid :uint (lid-x))
                     (declare lane :uint (% lid 32))
                     (declare part :uint (/ lid 32))
                     (declare o :uint (+ (* (wgid-x) 32) lane))
                     (declare len :uint (/ (+ words 15) 16))
                     (declare g0 :uint (* part len))
                     (declare g1 :uint (+ g0 len))
                     (when (> g1 words) (set g1 words))
                     (declare base :uint (+ (* (wgid-x) (* 32 words)) lane))
                     (declare ah :int 0)
                     (declare al :int 0)
                     (when (< o out)
                       (for (g g0 g1)
                         (declare u :uint (bitcast-u (aref W (+ base (* g 32)))))
                         (set ah (+ ah (sdot (bitcast-u (aref HI g)) u)))
                         (set al (+ al (sdot (bitcast-u (aref LO g)) u)))))
                     (store-shared SH lid (bitcast-f ah))
                     (store-shared SL lid (bitcast-f al))
                     (barrier)
                     (when (< lid 32)
                       (when (< o out)
                         (declare th :int 0)
                         (declare tl :int 0)
                         (for (k 0 16)
                           (set th (+ th (bitcast-i (bitcast-u (aref-shared SH (+ (* k 32) lane))))))
                           (set tl (+ tl (bitcast-i (bitcast-u (aref-shared SL (+ (* k 32) lane)))))))
                         (store (aref Y o)
                                (+ (aref BIAS o)
                                   (* (* (aref BETA o) (aref GAMMA 0))
                                      (+ (float th) (/ (float tl) 254.0))))))))))
      nelisp-gpu-kernels)
;; One int8 scale per BLOCK columns: one thread per packed word, the same
;; rounding as `pack-act-rows'.
(push (cons 'pack-act-block
            '(:buffers (X XQ GAMMA) :push (cols ng block) :local-size 64
              :body ((declare w :uint (gid-x))
                     (when (< w ng)
                       (declare b :uint (/ (* w 4) block))
                       (declare hi :uint (* (+ b 1) block))
                       (when (> hi cols) (set hi cols))
                       (declare amax :float 0.0)
                       (for (j (* b block) hi)
                         (declare v :float (aref X j))
                         (when (< v 0.0) (set v (- 0.0 v)))
                         (when (> v amax) (set amax v)))
                       (declare gamma :float (/ amax 127.0))
                       (when (= (* w 4) (* b block)) (store (aref GAMMA b) gamma))
                       (declare word :uint 0)
                       (for (l 0 4)
                         (declare c :uint (+ (* w 4) l))
                         (declare q :float 0.0)
                         (when (< c cols)
                           (when (> gamma 0.0) (set q (/ (aref X c) gamma))))
                         (declare aq :float q)
                         (when (< q 0.0) (set aq (- 0.0 q)))
                         (declare ri :uint (uint (+ aq 0.5)))
                         (when (> ri 127) (set ri 127))
                         (when (< q 0.0) (set ri (% (- 256 ri) 256)))
                         (set word (bor word (<< ri (* l 8)))))
                       (store (aref XQ w) (bitcast-f word))))))
      nelisp-gpu-kernels)
;; WPB is the number of packed words per scale.
(push (cons 'linear-int8-block
            '(:buffers (XQ GAMMA W BIAS BETA Y) :push (out words wpb) :local-size 64
              :body ((declare o :uint (gid-x))
                     (when (< o out)
                       (declare base :uint (* o words))
                       (declare acc :float 0.0)
                       (for (b 0 (/ words wpb))
                         (declare a :int 0)
                         (for (g (* b wpb) (* (+ b 1) wpb))
                           (set a (+ a (sdot (bitcast-u (aref XQ g))
                                             (bitcast-u (aref W (+ base g)))))))
                         (set acc (+ acc (* (aref GAMMA b) (float a)))))
                       (store (aref Y o) (+ (aref BIAS o) (* (aref BETA o) acc)))))))
      nelisp-gpu-kernels)
;; f32 activations.
(push (cons 'linear-int8-f32
            '(:buffers (X W BIAS BETA Y) :push (out words) :local-size 64
              :body ((declare o :uint (gid-x))
                     (when (< o out)
                       (declare base :uint (* o words))
                       (declare acc :float 0.0)
                       (for (g 0 words)
                         (declare u :uint (bitcast-u (aref W (+ base g))))
                         (declare v0 :int (bitcast-i (<< u 24)))
                         (declare v1 :int (bitcast-i (<< u 16)))
                         (declare v2 :int (bitcast-i (<< u 8)))
                         (declare v3 :int (bitcast-i u))
                         (declare xb :uint (* g 4))
                         (set acc (+ acc (* (float (>>s v0 24)) (aref X xb))))
                         (set acc (+ acc (* (float (>>s v1 24)) (aref X (+ xb 1)))))
                         (set acc (+ acc (* (float (>>s v2 24)) (aref X (+ xb 2)))))
                         (set acc (+ acc (* (float (>>s v3 24)) (aref X (+ xb 3))))))
                       (store (aref Y o) (+ (aref BIAS o) (* (aref BETA o) acc)))))))
      nelisp-gpu-kernels)
;; Test support: (LG[TG], max LG, sum of exp(LG - max)), from which the host
;; takes the log probability.
(push (cons 'logit-at
            '(:buffers (LG TG OUT) :push (n) :local-size 64
              :body ((declare idx :uint (gid-x))
                     (when (= idx 0)
                       (declare mx :float (aref LG 0))
                       (for (j 1 n)
                         (declare v :float (aref LG j))
                         (when (> v mx) (set mx v)))
                       (declare z :float 0.0)
                       (for (k 0 n) (set z (+ z (exp (- (aref LG k) mx)))))
                       (store (aref OUT 0) (aref LG (uint (aref TG 0))))
                       (store (aref OUT 1) mx)
                       (store (aref OUT 2) z)))))
      nelisp-gpu-kernels)

;; As `logit-at', with the work split over one workgroup: each thread takes a
;; range of the logits, so the sum of exponentials is also more accurate than
;; one long running sum.
(push (cons 'logit-at-par
            '(:buffers (LG TG OUT) :push (n) :local-size 256 :shared ((MB 256) (ZB 256))
              :body ((declare lid :uint (lid-x))
                     (declare len :uint (/ (+ n 255) 256))
                     (declare lo :uint (* lid len))
                     (declare hi :uint (+ lo len))
                     (when (> hi n) (set hi n))
                     (declare m :float -1.0e30)
                     (for (j lo hi)
                       (declare v :float (aref LG j))
                       (when (> v m) (set m v)))
                     (store-shared MB lid m)
                     (barrier)
                     (declare mx :float -1.0e30)
                     (for (b 0 256) (when (> (aref-shared MB b) mx) (set mx (aref-shared MB b))))
                     (declare z :float 0.0)
                     (for (k lo hi) (set z (+ z (exp (- (aref LG k) mx)))))
                     (store-shared ZB lid z)
                     (barrier)
                     (when (= lid 0)
                       (declare t0 :float 0.0)
                       (for (c 0 256) (set t0 (+ t0 (aref-shared ZB c))))
                       (store (aref OUT 0) (aref LG (uint (aref TG 0))))
                       (store (aref OUT 1) mx)
                       (store (aref OUT 2) t0)))))
      nelisp-gpu-kernels)

;; RMSNorm of rows of length N, neither stage on one thread per row: the sum
;; of squares of each CHUNK elements...
(push (cons 'norm-sums
            '(:buffers (X M) :push (total chunk) :local-size 64
              :body ((declare c :uint (gid-x))
                     (when (< (* c chunk) total)
                       (declare ss :float 0.0)
                       (for (j (* c chunk) (+ (* c chunk) chunk))
                         (declare v :float (aref X j))
                         (set ss (+ ss (* v v))))
                       (store (aref M c) ss)))))
      nelisp-gpu-kernels)
;; ...then one thread per element, with the epsilon of `rmsnorm-istd'.
(push (cons 'norm-apply
            '(:buffers (X M G Y) :push (total n chunk) :local-size 64
              :body ((declare idx :uint (gid-x))
                     (when (< idx total)
                       (declare per :uint (/ n chunk))
                       (declare first :uint (* (/ idx n) per))
                       (declare ss :float 0.0)
                       (for (k first (+ first per)) (set ss (+ ss (aref M k))))
                       (store (aref Y idx)
                              (* (* (aref X idx)
                                    (/ 1.0 (sqrt (+ (/ ss (float n)) 0.000001))))
                                 (aref G (% idx n))))))))
      nelisp-gpu-kernels)

;; --- chunked decode: many tokens per submit ----------------------------------
;; The same arithmetic as the one-token kernels, over ROWS token rows.  Row R
;; sits at position POS[0]+R.
(push (cons 'embed-rows-int8
            '(:buffers (TOK W S C) :push (rows dim words block) :local-size 64
              :body ((declare idx :uint (gid-x))
                     (when (< idx (* rows dim))
                       (declare i :uint (% idx dim))
                       (declare tk :uint (uint (aref TOK (/ idx dim))))
                       (declare at :uint (+ (* (/ tk block) (* block words))
                                            (+ (* (/ i 4) block) (% tk block))))
                       (declare u :uint (bitcast-u (aref W at)))
                       (declare v :int (bitcast-i (<< u (- 24 (* (% i 4) 8)))))
                       (store (aref C idx) (* (float (>>s v 24)) (aref S tk)))))))
      nelisp-gpu-kernels)
(push (cons 'rope-half-rows
            '(:buffers (X POS Y) :push (rows nheads hd rbase) :local-size 64
              :body ((declare idx :uint (gid-x))
                     (declare half :uint (/ hd 2))
                     (when (< idx (* (* rows nheads) half))
                       (declare m :uint (% idx half))
                       (declare b0 :uint (* (/ idx half) hd))
                       (declare p :float (+ (aref POS 0) (float (/ idx (* nheads half)))))
                       (declare ex :float (/ (* 2.0 (float m)) (float hd)))
                       (declare theta :float (/ p (pow (bitcast-f rbase) ex)))
                       (declare c :float (cos theta))
                       (declare s :float (sin theta))
                       (declare a0 :float (aref X (+ b0 m)))
                       (declare a1 :float (aref X (+ b0 (+ m half))))
                       (store (aref Y (+ b0 m)) (- (* a0 c) (* a1 s)))
                       (store (aref Y (+ b0 (+ m half))) (+ (* a1 c) (* a0 s)))))))
      nelisp-gpu-kernels)
;; A row whose position is MAXSEQ or beyond is padding and is not kept.
(push (cons 'cache-append-rows
            '(:buffers (SRC POS CACHE) :push (total kvdim maxseq) :local-size 64
              :body ((declare idx :uint (gid-x))
                     (when (< idx total)
                       (declare p :uint (+ (uint (aref POS 0)) (/ idx kvdim)))
                       (when (< p maxseq)
                         (store (aref CACHE (+ (* p kvdim) (% idx kvdim)))
                                (aref SRC idx)))))))
      nelisp-gpu-kernels)
;; Causal GQA of ROWS queries over the cache: row R sees keys 0..POS[0]+R.
;; A thread scores a tile of eight rows by sixteen keys of one head, loading
;; four floats at a time (`load4').  Scalar loads cost twice as much with the
;; same tile, and a 16x16 tile's 256 sums do not fit in registers.  ROWS is a
;; multiple of 8 and HD of 4; dispatch ROWS/8 * HEADS * ceil(MAXSEQ/16) threads.
(let ((pre nil) (load nil) (step nil) (out nil))
  (dotimes (i 8)
    (let ((vs (cl-loop for c below 4 collect (intern (format "q%d-%d" i c)))))
      (dolist (v vs) (push `(declare ,v :float 0.0) pre))
      (push `(load4 Q (+ (+ qb (* ,i qs)) (* t 4)) ,@vs) load)))
  (dotimes (j 16)
    (let ((vs (cl-loop for c below 4 collect (intern (format "k%d-%d" j c)))))
      (dolist (v vs) (push `(declare ,v :float 0.0) pre))
      (push `(load4 CK (+ (+ kb (* ,j kvdim)) (* t 4)) ,@vs) load)))
  (dotimes (i 8)
    (dotimes (j 16)
      (let ((acc (intern (format "s%d-%d" i j))))
        (push `(declare ,acc :float 0.0) pre)
        (dotimes (c 4)
          (push `(set ,acc (+ ,acc (* ,(intern (format "q%d-%d" i c))
                                      ,(intern (format "k%d-%d" j c)))))
                step))
        (push `(when (< (+ kj ,j) maxseq)
                 (when (<= (+ kj ,j) (+ pos (+ row ,i)))
                   (store (aref S (+ (* (+ (* (+ row ,i) heads) h) maxseq)
                                     (+ kj ,j)))
                          (/ ,acc (sqrt (float hd))))))
              out))))
  (push (cons 'gqa-rows-scores
              `(:buffers (Q CK POS S) :push (heads kvheads hd maxseq) :local-size 64
                :vec4 (Q CK)
                :body ((declare idx :uint (gid-x))
                       (declare h :uint (% idx heads))
                       (declare g :uint (/ idx heads))
                       (declare ktiles :uint (/ (+ maxseq 15) 16))
                       (declare kj :uint (* (% g ktiles) 16))
                       (declare row :uint (* (/ g ktiles) 8))
                       (declare pos :uint (uint (aref POS 0)))
                       (when (<= kj (+ pos (+ row 7)))
                         (declare kvdim :uint (* kvheads hd))
                         (declare qs :uint (* heads hd))
                         (declare qb :uint (+ (* row qs) (* h hd)))
                         (declare kb :uint (+ (* kj kvdim)
                                              (* (/ h (/ heads kvheads)) hd)))
                         ,@(nreverse pre)
                         (for (t 0 (/ hd 4)) ,@(nreverse load) ,@(nreverse step))
                         ,@(nreverse out)))))
        nelisp-gpu-kernels))
;; One thread a row.  The exponential is taken twice rather than stored and
;; read back, which was slower.  MAXSEQ is a multiple of 4.
(let ((top nil) (sum nil) (div nil))
  (dotimes (k 4)
    (let ((v (intern (format "v%d" k))))
      (push `(when (< (+ j ,k) len) (when (> ,v mx) (set mx ,v))) top)
      (push `(when (< (+ j ,k) len) (set z (+ z (exp (- ,v mx))))) sum)
      (push `(when (< (+ j ,k) len)
               (store (aref P (+ at ,k)) (/ (exp (- ,v mx)) z)))
            div)))
  (push (cons 'gqa-rows-softmax
              `(:buffers (S POS P) :push (rows heads maxseq) :local-size 64
                :vec4 (S)
                :body ((declare i :uint (gid-x))
                       (when (< i (* rows heads))
                         (declare len :uint
                                  (+ (+ (uint (aref POS 0)) (/ i heads)) 1))
                         (when (> len maxseq) (set len maxseq))
                         (declare base :uint (* i maxseq))
                         (declare quads :uint (/ (+ len 3) 4))
                         (declare mx :float -1.0e30)
                         (declare v0 :float 0.0) (declare v1 :float 0.0)
                         (declare v2 :float 0.0) (declare v3 :float 0.0)
                         (declare j :uint 0)
                         (for (a 0 quads)
                           (set j (* a 4))
                           (load4 S (+ base j) v0 v1 v2 v3)
                           ,@(nreverse top))
                         (declare z :float 0.0)
                         (for (b 0 quads)
                           (set j (* b 4))
                           (load4 S (+ base j) v0 v1 v2 v3)
                           ,@(nreverse sum))
                         (for (c 0 quads)
                           (set j (* c 4))
                           (declare at :uint (+ base j))
                           (load4 S at v0 v1 v2 v3)
                           ,@(nreverse div))))))
        nelisp-gpu-kernels))
;; The context, a tile of four rows by sixteen columns per thread, four keys a
;; turn.  ROWS is a multiple of 4, HD of 16 and MAXSEQ of 4; CV holds MAXSEQ
;; keys.  dispatch ROWS/4 * HEADS * HD/16 threads.
(let ((pre nil) (loadp nil) (loadv nil) (step nil) (out nil))
  (dotimes (i 4)
    (let ((ps (cl-loop for x below 4 collect (intern (format "p%d-%d" i x)))))
      (dolist (p ps) (push `(declare ,p :float 0.0) pre))
      (push `(load4 P (+ (* (+ (* (+ row ,i) heads) h) maxseq) j) ,@ps) loadp)
      (dotimes (x 4)
        (push `(when (> (+ j ,x) (+ pos (+ row ,i))) (set ,(nth x ps) 0.0))
              loadp))))
  (dotimes (x 4)
    (dotimes (n 4)
      (let ((vs (cl-loop for y below 4
                         collect (intern (format "v%d-%d" x (+ (* 4 n) y))))))
        (dolist (v vs) (push `(declare ,v :float 0.0) pre))
        (push `(load4 CV (+ (+ (* (+ j ,x) kvdim) off) ,(* 4 n)) ,@vs) loadv))))
  (dotimes (i 4)
    (dotimes (k 16)
      (let ((a (intern (format "a%d-%d" i k))))
        (push `(declare ,a :float 0.0) pre)
        (dotimes (x 4)
          (push `(set ,a (+ ,a (* ,(intern (format "p%d-%d" i x))
                                  ,(intern (format "v%d-%d" x k)))))
                step))
        (push `(store (aref C (+ (* (+ (* (+ row ,i) heads) h) hd) (+ t ,k))) ,a)
              out))))
  (push (cons 'gqa-rows-context
              `(:buffers (P CV POS C) :push (heads kvheads hd maxseq) :local-size 64
                :vec4 (P CV)
                :body ((declare idx :uint (gid-x))
                       (declare tt :uint (/ hd 16))
                       (declare t :uint (* (% idx tt) 16))
                       (declare g :uint (/ idx tt))
                       (declare h :uint (% g heads))
                       (declare row :uint (* (/ g heads) 4))
                       (declare pos :uint (uint (aref POS 0)))
                       (declare kvdim :uint (* kvheads hd))
                       (declare off :uint (+ (* (/ h (/ heads kvheads)) hd) t))
                       (declare len :uint (+ pos (+ row 4)))
                       (when (> len maxseq) (set len maxseq))
                       ,@(nreverse pre)
                       (for (n 0 (/ (+ len 3) 4))
                         (declare j :uint (* n 4))
                         ,@(nreverse loadp) ,@(nreverse loadv) ,@(nreverse step))
                       ,@(nreverse out))))
        nelisp-gpu-kernels))

;; The softmax of the scores without a thread that walks a whole row: the
;; maximum of each 32 keys, then the exponentials and their sum per 32 keys,
;; then the division.  One row per thread took 5 of a token's 27 ms at position
;; 1000.  A row of S, P is (row*HEADS + head) * MAXSEQ; M and Z hold NB =
;; ceil(MAXSEQ/32) values a row.  dispatch HEADS * NB
;; threads, ROWS being 1.
(push (cons 'gqa-block-max
            '(:buffers (S POS M) :push (rows heads maxseq) :local-size 64
              :body ((declare idx :uint (gid-x))
                     (declare nb :uint (/ (+ maxseq 31) 32))
                     (when (< idx (* (* rows heads) nb))
                       (declare i :uint (/ idx nb))
                       (declare len :uint (+ (+ (uint (aref POS 0)) (/ i heads)) 1))
                       (when (> len maxseq) (set len maxseq))
                       (declare lo :uint (* (% idx nb) 32))
                       (declare hi :uint (+ lo 32))
                       (when (> hi len) (set hi len))
                       (declare mx :float -1.0e30)
                       (for (j lo hi)
                         (declare v :float (aref S (+ (* i maxseq) j)))
                         (when (> v mx) (set mx v)))
                       (store (aref M idx) mx)))))
      nelisp-gpu-kernels)
(push (cons 'gqa-block-exp
            '(:buffers (S M POS P Z) :push (rows heads maxseq) :local-size 64
              :body ((declare idx :uint (gid-x))
                     (declare nb :uint (/ (+ maxseq 31) 32))
                     (when (< idx (* (* rows heads) nb))
                       (declare i :uint (/ idx nb))
                       (declare len :uint (+ (+ (uint (aref POS 0)) (/ i heads)) 1))
                       (when (> len maxseq) (set len maxseq))
                       (declare lo :uint (* (% idx nb) 32))
                       (declare hi :uint (+ lo 32))
                       (when (> hi len) (set hi len))
                       (declare mx :float -1.0e30)
                       (for (b 0 (/ (+ len 31) 32))
                         (declare v :float (aref M (+ (* i nb) b)))
                         (when (> v mx) (set mx v)))
                       (declare z :float 0.0)
                       (for (j lo hi)
                         (declare e :float (exp (- (aref S (+ (* i maxseq) j)) mx)))
                         (store (aref P (+ (* i maxseq) j)) e)
                         (set z (+ z e)))
                       (store (aref Z idx) z)))))
      nelisp-gpu-kernels)
(push (cons 'gqa-block-norm
            '(:buffers (Z POS P) :push (rows heads maxseq) :local-size 64
              :body ((declare idx :uint (gid-x))
                     (declare nb :uint (/ (+ maxseq 31) 32))
                     (when (< idx (* (* rows heads) nb))
                       (declare i :uint (/ idx nb))
                       (declare len :uint (+ (+ (uint (aref POS 0)) (/ i heads)) 1))
                       (when (> len maxseq) (set len maxseq))
                       (declare lo :uint (* (% idx nb) 32))
                       (declare hi :uint (+ lo 32))
                       (when (> hi len) (set hi len))
                       (when (< lo hi)
                         (declare z :float 0.0)
                         (for (b 0 (/ (+ len 31) 32))
                           (set z (+ z (aref Z (+ (* i nb) b)))))
                         (for (j lo hi)
                           (store (aref P (+ (* i maxseq) j))
                                  (/ (aref P (+ (* i maxseq) j)) z))))))))
      nelisp-gpu-kernels)
;; `pack-split-par' for ROWS rows of 4*NG columns, each with its own scale;
;; M holds NCHUNK maxima per row from `amax-chunks'.
(push (cons 'pack-split-rows
            '(:buffers (X M HI LO GAMMA) :push (rows ng nchunk) :local-size 64
              :body ((declare idx :uint (gid-x))
                     (when (< idx (* rows ng))
                       (declare row :uint (/ idx ng))
                       (declare w :uint (% idx ng))
                       (declare amax :float 0.0)
                       (for (i (* row nchunk) (+ (* row nchunk) nchunk))
                         (when (> (aref M i) amax) (set amax (aref M i))))
                       (declare gamma :float (/ amax 127.0))
                       (when (= w 0) (store (aref GAMMA row) gamma))
                       (declare hw :uint 0)
                       (declare lw :uint 0)
                       (for (l 0 4)
                         (declare q :float 0.0)
                         (when (> gamma 0.0)
                           (set q (/ (aref X (+ (* idx 4) l)) gamma)))
                         (declare aq :float q)
                         (when (< q 0.0) (set aq (- 0.0 q)))
                         (declare ri :uint (uint (+ aq 0.5)))
                         (when (> ri 127) (set ri 127))
                         (declare res :float (* (- aq (float ri)) 254.0))
                         (declare ar :float res)
                         (when (< res 0.0) (set ar (- 0.0 res)))
                         (declare li :uint (uint (+ ar 0.5)))
                         (when (> li 127) (set li 127))
                         (declare neg :uint 0)
                         (when (< q 0.0) (set neg 1))
                         (declare lneg :uint neg)
                         (when (< res 0.0) (set lneg (- 1 neg)))
                         (when (= neg 1) (set ri (% (- 256 ri) 256)))
                         (when (= lneg 1) (set li (% (- 256 li) 256)))
                         (set hw (bor hw (<< ri (* l 8))))
                         (set lw (bor lw (<< li (* l 8)))))
                       (store (aref HI idx) (bitcast-f hw))
                       (store (aref LO idx) (bitcast-f lw))))))
      nelisp-gpu-kernels)

;; `linear-int8-split' for many rows.  A workgroup owns 64 outputs and four
;; token rows: their packed activations, 64 words at a time, go to shared
;; memory once, so each weight word is read once per four rows and the
;; activations once per workgroup instead of once per thread.  ROWS is a
;; multiple of 4 and OUT of 64.  Two weight words are loaded before either is
;; used, which keeps more loads in flight.  Six times the speed of one row per thread.
;; Group order decides the speed: NEAR neighbouring workgroups take the same 64
;; outputs for successive row groups, so their weights are still in L2.  NEAR
;; must divide ROWS/4; 1 streams the whole matrix once per four rows.
(let ((acc nil) (add nil) (out nil))
  (dotimes (r 4)
    (let ((ah (intern (format "ah%d" r))) (al (intern (format "al%d" r))))
      (setq acc (append acc `((declare ,ah :int 0) (declare ,al :int 0)))
            add (append add
                        `((set ,ah (+ ,ah (sdot (bitcast-u (aref-shared A (+ ,(* r 128) g))) u)))
                          (set ,al (+ ,al (sdot (bitcast-u (aref-shared A (+ ,(+ (* r 128) 64) g))) u)))
                          (set ,ah (+ ,ah (sdot (bitcast-u (aref-shared A (+ ,(+ (* r 128) 1) g))) u1)))
                          (set ,al (+ ,al (sdot (bitcast-u (aref-shared A (+ ,(+ (* r 128) 65) g))) u1)))))
            out (append out
                        `((store (aref Y (+ (* (+ first ,r) out) o))
                                 (+ (aref BIAS o)
                                    (* (* (aref BETA o) (aref GAMMA (+ first ,r)))
                                       (+ (float ,ah) (/ (float ,al) 254.0))))))))))
  (push (cons 'linear-int8-split-rows
              `(:buffers (HI LO GAMMA W BIAS BETA Y) :push (out words near) :local-size 64
                :shared ((A 512))
                :body ((declare idx :uint (gid-x))
                       (declare wg :uint (/ idx 64))
                       (declare nb :uint (/ out 64))
                       (declare o :uint (+ (* (% (/ wg near) nb) 64) (% idx 64)))
                       (declare first :uint
                                (* (+ (* (/ wg (* near nb)) near) (% wg near)) 4))
                       (declare base :uint (+ (* (/ o 32) (* 32 words)) (% o 32)))
                       ,@acc
                       (for (b 0 (/ words 64))
                         (for (k 0 8)
                           (declare e :uint (+ (% idx 64) (* k 64)))
                           (declare at :uint (+ (* (+ first (/ e 128)) words)
                                                (+ (* b 64) (% e 64))))
                           (when (< (% e 128) 64) (store-shared A e (aref HI at)))
                           (when (>= (% e 128) 64) (store-shared A e (aref LO at))))
                         (barrier)
                         (for (s 0 32)
                           (declare g :uint (* s 2))
                           (declare u :uint (bitcast-u (aref W (+ base (* (+ (* b 64) g) 32)))))
                           (declare u1 :uint (bitcast-u (aref W (+ base (* (+ (* b 64) (+ g 1)) 32)))))
                           ,@add)
                         (barrier))
                       ,@out)))
        nelisp-gpu-kernels))

;; `linear-int8-split-rows' with a tile per thread: four adjacent rows of W,
;; which one `load4' brings, by eight token rows.  A weight word is loaded once
;; per eight rows and an activation word shared by four outputs, so the dot
;; products, not the loads, take the time.  Same integer sums, so the same
;; result.  OUT is a multiple of 512, ROWS of 8; NEAR divides ROWS/8.
(push (cons 'linear-int8-split-tile
            (let (decl loads uses stores)
              (dotimes (j 4)
                (dotimes (r 8)
                  (dolist (q '("h" "l"))
                    (push `(declare ,(intern (format "s%s%d-%d" q j r)) :int 0) decl))))
              (dotimes (x 2)
                (let (fs)
                  (dotimes (j 4)
                    (let ((f (intern (format "f%d-%d" x j))))
                      (push `(declare ,f :float 0.0) decl)
                      (push f fs)))
                  (push `(load4 W (+ base (* (+ (* b 64) (+ g0 ,x)) 32)) ,@(reverse fs)) loads))
                (dotimes (j 4)
                  (push `(declare ,(intern (format "w%d-%d" x j)) :uint
                                  (bitcast-u ,(intern (format "f%d-%d" x j))))
                        loads)))
              (dotimes (x 2)
                (dotimes (r 8)
                  (dotimes (q 2)
                    (let ((a (intern (format "a%d-%d-%d" x r q))))
                      (push `(declare ,a :uint
                                      (bitcast-u (aref-shared A (+ (+ ,(* (+ (* r 2) q) 64) g0) ,x))))
                            uses)
                      (dotimes (j 4)
                        (let ((s (intern (format "s%s%d-%d" (if (= q 0) "h" "l") j r))))
                          (push `(set ,s (+ ,s (sdot ,a ,(intern (format "w%d-%d" x j))))) uses)))))))
              (dotimes (j 4)
                (dotimes (r 8)
                  (push `(store (aref Y (+ (* (+ first ,r) out) (+ o ,j)))
                                (+ (aref BIAS (+ o ,j))
                                   (* (* (aref BETA (+ o ,j)) (aref GAMMA (+ first ,r)))
                                      (+ (float ,(intern (format "sh%d-%d" j r)))
                                         (/ (float ,(intern (format "sl%d-%d" j r))) 254.0)))))
                        stores)))
              `(:buffers (HI LO GAMMA W BIAS BETA Y) :push (out words near) :local-size 128
                :vec4 (W) :shared ((A 1024))
                :body ((declare idx :uint (gid-x))
                       (declare wg :uint (/ idx 128))
                       (declare nb :uint (/ out 512))
                       (declare o :uint (+ (* (% (/ wg near) nb) 512) (* (% idx 128) 4)))
                       (declare first :uint
                                (* (+ (* (/ wg (* near nb)) near) (% wg near)) 8))
                       (declare base :uint (+ (* (/ o 32) (* 32 words)) (% o 32)))
                       ,@(nreverse decl)
                       (for (b 0 (/ words 64))
                         (for (k 0 8)
                           (declare e :uint (+ (% idx 128) (* k 128)))
                           (declare at :uint (+ (* (+ first (/ e 128)) words)
                                                (+ (* b 64) (% e 64))))
                           (when (< (% e 128) 64) (store-shared A e (aref HI at)))
                           (when (>= (% e 128) 64) (store-shared A e (aref LO at))))
                         (barrier)
                         (for (s 0 32)
                           (declare g0 :uint (* s 2))
                           ,@(nreverse loads)
                           ,@(nreverse uses))
                         (barrier))
                       ,@(nreverse stores)))))
      nelisp-gpu-kernels)

;; One int8 part with a scale per block of 8 words (32 columns), made from the
;; two parts of the split packings: Q holds round(x * 127 / m) of each block,
;; m its largest magnitude, and S[block] = gamma * m / 127.  One thread per
;; block; rows of WORDS words follow each other.
(push (cons 'split-to-block
            (let (decl load4s maxes packs)
              (dotimes (w 8)
                (dolist (b (quote ("h" "l")))
                  (push `(declare ,(intern (format "f%s%d" b w)) :float 0.0) decl)))
              (dolist (k (quote (0 4)))
                (dolist (b (quote (("h" . HI) ("l" . LO))))
                  (push `(load4 ,(cdr b) (+ base ,k)
                                ,@(cl-loop for n below 4 collect (intern (format "f%s%d" (car b) (+ k n)))))
                        load4s)))
              (dotimes (w 8)
                (let ((h (intern (format "h%d" w))) (l (intern (format "l%d" w))) (out (intern (format "w%d" w))))
                  (push `(declare ,h :uint (bitcast-u ,(intern (format "fh%d" w)))) load4s)
                  (push `(declare ,l :uint (bitcast-u ,(intern (format "fl%d" w)))) load4s)
                  (push `(declare ,out :uint 0) packs)
                  (dotimes (e 4)
                    (let ((x (intern (format "x%d-%d" w e))) (a (intern (format "a%d-%d" w e)))
                          (r (intern (format "r%d-%d" w e))) (sh (- 24 (* e 8))))
                      (push `(declare ,x :float
                                      (+ (float (>>s (bitcast-i (<< ,h ,sh)) 24))
                                         (/ (float (>>s (bitcast-i (<< ,l ,sh)) 24)) 254.0)))
                            maxes)
                      (push `(declare ,a :float ,x) maxes)
                      (push `(when (< ,x 0.0) (set ,a (- 0.0 ,x))) maxes)
                      (push `(when (> ,a m) (set m ,a)) maxes)
                      (push `(declare ,r :uint 0) packs)
                      (push `(set ,r 0) packs)
                      (push `(when (> m 0.0) (set ,r (uint (+ (/ (* ,a 127.0) m) 0.5)))) packs)
                      (push `(when (> ,r 127) (set ,r 127)) packs)
                      (push `(when (< ,x 0.0) (set ,r (% (- 256 ,r) 256))) packs)
                      (push `(set ,out (bor ,out (<< ,r ,(* e 8)))) packs)))
                  (push `(store (aref Q (+ base ,w)) (bitcast-f ,out)) packs)))
              `(:buffers (HI LO GAMMA Q S) :push (words n) :local-size 64 :vec4 (HI LO)
                :body ((declare i :uint (gid-x))
                       (when (< i n)
                         (declare base :uint (* i 8))
                         (declare m :float 0.0)
                         ,@(nreverse decl)
                         ,@(nreverse load4s)
                         ,@(nreverse maxes)
                         (store (aref S i) (/ (* (aref GAMMA (/ base words)) m) 127.0))
                         ,@(nreverse packs))))))
      nelisp-gpu-kernels)

;; `linear-int8-split-tile' for one activation part with a scale per 32
;; columns: Y[r][o] = BIAS[o] + BETA[o] * sum over blocks of S[r][block] times
;; the integer product of the block.  One dot per weight word and row.
(push (cons 'linear-int8-block-tile
            (let (decl loads uses adds stores)
              (dotimes (j 4)
                (dotimes (r 8)
                  (push `(declare ,(intern (format "s%d-%d" j r)) :int 0) decl)
                  (push `(declare ,(intern (format "t%d-%d" j r)) :float 0.0) decl)))
              (dotimes (x 2)
                (let (fs)
                  (dotimes (j 4)
                    (let ((f (intern (format "f%d-%d" x j))))
                      (push `(declare ,f :float 0.0) decl)
                      (push f fs)))
                  (push `(load4 W (+ base (* (+ (* b 64) (+ g0 ,x)) 32)) ,@(reverse fs)) loads))
                (dotimes (j 4)
                  (push `(declare ,(intern (format "w%d-%d" x j)) :uint
                                  (bitcast-u ,(intern (format "f%d-%d" x j))))
                        loads)))
              (dotimes (x 2)
                (dotimes (r 8)
                  (let ((a (intern (format "a%d-%d" x r))))
                    (push `(declare ,a :uint
                                    (bitcast-u (aref-shared A (+ (+ ,(* r 64) g0) ,x))))
                          uses)
                    (dotimes (j 4)
                      (let ((s (intern (format "s%d-%d" j r))))
                        (push `(set ,s (+ ,s (sdot ,a ,(intern (format "w%d-%d" x j))))) uses))))))
              (dotimes (j 4)
                (dotimes (r 8)
                  (let ((s (intern (format "s%d-%d" j r)))
                        (tt (intern (format "t%d-%d" j r))))
                    (push `(set ,tt (+ ,tt (* (float ,s)
                                              (aref-shared T (+ ,(* r 8) c)))))
                          adds)
                    (push `(set ,s 0) adds)
                    (push `(store (aref Y (+ (* (+ first ,r) out) (+ o ,j)))
                                  (+ (aref BIAS (+ o ,j)) (* (aref BETA (+ o ,j)) ,tt)))
                          stores))))
              `(:buffers (Q S W BIAS BETA Y) :push (out words near) :local-size 128
                :vec4 (W) :shared ((A 512) (T 64))
                :body ((declare idx :uint (gid-x))
                       (declare lid :uint (% idx 128))
                       (declare wg :uint (/ idx 128))
                       (declare nb :uint (/ out 512))
                       (declare o :uint (+ (* (% (/ wg near) nb) 512) (* lid 4)))
                       (declare first :uint
                                (* (+ (* (/ wg (* near nb)) near) (% wg near)) 8))
                       (declare base :uint (+ (* (/ o 32) (* 32 words)) (% o 32)))
                       ,@(nreverse decl)
                       (for (b 0 (/ words 64))
                         (for (k 0 4)
                           (declare e :uint (+ lid (* k 128)))
                           (store-shared A e (aref Q (+ (* (+ first (/ e 64)) words)
                                                        (+ (* b 64) (% e 64))))))
                         (when (< lid 64)
                           (store-shared T lid
                                         (aref S (+ (* (+ first (/ lid 8)) (/ words 8))
                                                    (+ (* b 8) (% lid 8))))))
                         (barrier)
                         (for (c 0 8)
                           (for (s 0 4)
                             (declare g0 :uint (+ (* c 8) (* s 2)))
                             ,@(nreverse loads)
                             ,@(nreverse uses))
                           ,@(nreverse adds))
                         (barrier))
                       ,@(nreverse stores)))))
      nelisp-gpu-kernels)

;; Chunk attention for heads of 128, a workgroup sharing what it reads.
;; `gqa-tile-scores': 16 rows by 128 keys of one head.  The group copies 16
;; dimensions of its queries and keys to shared memory; a thread takes four
;; rows by eight keys.  Sums run over the dimensions in order, as in
;; `gqa-rows-scores'.  MAXSEQ is a multiple of 4, ROWS of 16.  Dispatch
;; ROWS/16 * HEADS * ceil(MAXSEQ/128) groups.
(push (cons 'gqa-tile-scores
            (let (decl loads uses out)
              (dotimes (i 4)
                (dotimes (j 8)
                  (push `(declare ,(intern (format "s%d-%d" i j)) :float 0.0) decl)))
              (dotimes (c 16)
                (dotimes (i 4)
                  (push `(declare ,(intern (format "q%d-%d" i c)) :float
                                  (aref-shared SQ (+ (* (+ r0 ,i) 16) ,c)))
                        uses))
                (dotimes (j 8)
                  (push `(declare ,(intern (format "k%d-%d" j c)) :float
                                  (aref-shared SK (+ (* (+ k0 ,j) 16) ,c)))
                        uses))
                (dotimes (i 4)
                  (dotimes (j 8)
                    (let ((s (intern (format "s%d-%d" i j))))
                      (push `(set ,s (+ ,s (* ,(intern (format "q%d-%d" i c))
                                              ,(intern (format "k%d-%d" j c)))))
                            uses)))))
              (dotimes (i 4)
                (dotimes (j 8)
                  (push `(when (< (+ kj (+ k0 ,j)) maxseq)
                           (when (<= (+ kj (+ k0 ,j)) (+ pos (+ row (+ r0 ,i))))
                             (store (aref S (+ (* (+ (* (+ row (+ r0 ,i)) heads) h) maxseq)
                                               (+ kj (+ k0 ,j))))
                                    (/ ,(intern (format "s%d-%d" i j)) root))))
                        out)))
              `(:buffers (Q CK POS S) :push (heads kvheads hd maxseq) :local-size 64
                :vec4 (Q CK) :shared ((SQ 256) (SK 2048))
                :body ((declare lid :uint (lid-x))
                       (declare g :uint (wgid-x))
                       (declare h :uint (% g heads))
                       (declare g2 :uint (/ g heads))
                       (declare ktiles :uint (/ (+ maxseq 127) 128))
                       (declare kj :uint (* (% g2 ktiles) 128))
                       (declare row :uint (* (/ g2 ktiles) 16))
                       (declare pos :uint (uint (aref POS 0)))
                       (when (<= kj (+ pos (+ row 15)))
                         (declare qs :uint (* heads hd))
                         (declare kvdim :uint (* kvheads hd))
                         (declare off :uint (* (/ h (/ heads kvheads)) hd))
                         (declare r0 :uint (* (% lid 4) 4))
                         (declare k0 :uint (* (/ lid 4) 8))
                         (declare root :float (sqrt (float hd)))
                         (declare qr :uint (/ lid 4))
                         (declare qc :uint (% lid 4))
                         (declare f0 :float 0.0) (declare f1 :float 0.0)
                         (declare f2 :float 0.0) (declare f3 :float 0.0)
                         (declare at :uint 0)
                         (declare sh :uint 0)
                         (declare key :uint 0)
                         ,@(nreverse decl)
                         (for (b 0 (/ hd 16))
                           ;; queries: 16 rows of 4 vectors
                           (set at (+ (+ (* (+ row qr) qs) (* h hd)) (+ (* b 16) (* qc 4))))
                           (load4 Q at f0 f1 f2 f3)
                           (set sh (+ (* qr 16) (* qc 4)))
                           (store-shared SQ sh f0) (store-shared SQ (+ sh 1) f1)
                           (store-shared SQ (+ sh 2) f2) (store-shared SQ (+ sh 3) f3)
                           ;; keys: 128 of 4 vectors, 8 a thread
                           (for (n 0 8)
                             (set sh (+ (* n 64) lid))
                             (set key (+ kj (/ sh 4)))
                             (when (>= key maxseq) (set key (- maxseq 1)))
                             (set at (+ (+ (* key kvdim) off) (+ (* b 16) (* (% sh 4) 4))))
                             (load4 CK at f0 f1 f2 f3)
                             (store-shared SK (* sh 4) f0)
                             (store-shared SK (+ (* sh 4) 1) f1)
                             (store-shared SK (+ (* sh 4) 2) f2)
                             (store-shared SK (+ (* sh 4) 3) f3))
                           (barrier)
                           ;; 16 key groups of 8
                           ,@(nreverse loads)
                           ,@(nreverse uses)
                           (barrier))
                         ,@(nreverse out))))))
      nelisp-gpu-kernels)

;; One workgroup a row of scores: maximum, exponentials and division, the keys
;; shared out four at a time.  Dispatch ROWS * HEADS groups.
(push (cons 'gqa-group-softmax
            '(:buffers (S POS P) :push (rows heads maxseq) :local-size 64
              :vec4 (S) :shared ((MB 64) (ZB 64) (E 1024))
              :body ((declare lid :uint (lid-x))
                     (declare i :uint (wgid-x))
                     (declare len :uint (+ (+ (uint (aref POS 0)) (/ i heads)) 1))
                     (when (> len maxseq) (set len maxseq))
                     (declare base :uint (* i maxseq))
                     (declare quads :uint (/ (+ len 3) 4))
                     (declare v0 :float 0.0) (declare v1 :float 0.0)
                     (declare v2 :float 0.0) (declare v3 :float 0.0)
                     (declare mx :float -1.0e30)
                     (declare j :uint 0)
                     (declare q :uint 0)
                     (for (a 0 (/ (+ quads 63) 64))
                       (set q (+ (* a 64) lid))
                       (when (< q quads)
                         (set j (* q 4))
                         (load4 S (+ base j) v0 v1 v2 v3)
                         (when (> v0 mx) (set mx v0))
                         (when (< (+ j 1) len) (when (> v1 mx) (set mx v1)))
                         (when (< (+ j 2) len) (when (> v2 mx) (set mx v2)))
                         (when (< (+ j 3) len) (when (> v3 mx) (set mx v3)))))
                     (store-shared MB lid mx)
                     (barrier)
                     (for (m 0 64)
                       (when (> (aref-shared MB m) mx) (set mx (aref-shared MB m))))
                     (declare z :float 0.0)
                     (for (b 0 (/ (+ quads 63) 64))
                       (set q (+ (* b 64) lid))
                       (when (< q quads)
                         (set j (* q 4))
                         (load4 S (+ base j) v0 v1 v2 v3)
                         (set v0 (exp (- v0 mx)))
                         (set v1 (exp (- v1 mx)))
                         (set v2 (exp (- v2 mx)))
                         (set v3 (exp (- v3 mx)))
                         (store (aref P (+ base j)) v0)
                         (set z (+ z v0))
                         (when (< (+ j 1) len) (store (aref P (+ base (+ j 1))) v1) (set z (+ z v1)))
                         (when (< (+ j 2) len) (store (aref P (+ base (+ j 2))) v2) (set z (+ z v2)))
                         (when (< (+ j 3) len) (store (aref P (+ base (+ j 3))) v3) (set z (+ z v3)))))
                     (store-shared ZB lid z)
                     (barrier)
                     (set z 0.0)
                     (for (n 0 64) (set z (+ z (aref-shared ZB n))))
                     (for (c 0 (/ (+ len 63) 64))
                       (set j (+ (* c 64) lid))
                       (when (< j len)
                         (store (aref P (+ base j)) (/ (aref P (+ base j)) z)))))))
      nelisp-gpu-kernels)

;; The context of 16 rows of one head of 128.  The group copies 16 keys of
;; probabilities and values to shared memory; a thread takes four rows by eight
;; columns.  Sums run over the keys in order, as in `gqa-rows-context'.  CV
;; holds MAXSEQ keys, a multiple of 4.  Dispatch ROWS/16 * HEADS groups.
(push (cons 'gqa-tile-context
            (let (decl loads uses out)
              (dotimes (i 4)
                (dotimes (x 8)
                  (push `(declare ,(intern (format "a%d-%d" i x)) :float 0.0) decl)))
              (dotimes (k 16)
                (dotimes (i 4)
                  (push `(declare ,(intern (format "p%d-%d" i k)) :float
                                  (aref-shared SP (+ (* (+ r0 ,i) 16) ,k)))
                        uses))
                (dotimes (x 8)
                  (push `(declare ,(intern (format "v%d-%d" k x)) :float
                                  (aref-shared SV (+ (* ,k 128) (+ c0 ,x))))
                        uses))
                (dotimes (i 4)
                  (dotimes (x 8)
                    (let ((a (intern (format "a%d-%d" i x))))
                      (push `(set ,a (+ ,a (* ,(intern (format "p%d-%d" i k))
                                              ,(intern (format "v%d-%d" k x)))))
                            uses)))))
              (dotimes (i 4)
                (dotimes (x 8)
                  (push `(store (aref C (+ (* (+ (* (+ row (+ r0 ,i)) heads) h) hd)
                                           (+ c0 ,x)))
                                ,(intern (format "a%d-%d" i x)))
                        out)))
              `(:buffers (P CV POS C) :push (heads kvheads hd maxseq) :local-size 64
                :vec4 (P CV) :shared ((SP 256) (SV 2048))
                :body ((declare lid :uint (lid-x))
                       (declare g :uint (wgid-x))
                       (declare h :uint (% g heads))
                       (declare row :uint (* (/ g heads) 16))
                       (declare pos :uint (uint (aref POS 0)))
                       (declare kvdim :uint (* kvheads hd))
                       (declare off :uint (* (/ h (/ heads kvheads)) hd))
                       (declare len :uint (+ pos (+ row 16)))
                       (when (> len maxseq) (set len maxseq))
                       (declare r0 :uint (* (% lid 4) 4))
                       (declare c0 :uint (* (/ lid 4) 8))
                       (declare pr :uint (/ lid 4))
                       (declare pc :uint (% lid 4))
                       (declare f0 :float 0.0) (declare f1 :float 0.0)
                       (declare f2 :float 0.0) (declare f3 :float 0.0)
                       (declare sh :uint 0)
                       (declare key :uint 0)
                       (declare j :uint 0)
                       ,@(nreverse decl)
                       (for (n 0 (/ (+ len 15) 16))
                         (set j (* n 16))
                         ;; probabilities: 16 rows of 4 vectors, keys after a
                         ;; row's own position left out
                         (set key (+ j (* pc 4)))
                         (set f0 0.0) (set f1 0.0) (set f2 0.0) (set f3 0.0)
                         (when (< key maxseq)
                           (load4 P (+ (* (+ (* (+ row pr) heads) h) maxseq) key)
                                  f0 f1 f2 f3))
                         (when (> key (+ pos (+ row pr))) (set f0 0.0))
                         (when (> (+ key 1) (+ pos (+ row pr))) (set f1 0.0))
                         (when (> (+ key 2) (+ pos (+ row pr))) (set f2 0.0))
                         (when (> (+ key 3) (+ pos (+ row pr))) (set f3 0.0))
                         (set sh (+ (* pr 16) (* pc 4)))
                         (store-shared SP sh f0) (store-shared SP (+ sh 1) f1)
                         (store-shared SP (+ sh 2) f2) (store-shared SP (+ sh 3) f3)
                         ;; values: 16 keys of 32 vectors, 8 a thread
                         (for (m 0 8)
                           (set sh (+ (* m 64) lid))
                           (set key (+ j (/ sh 32)))
                           (when (>= key maxseq) (set key (- maxseq 1)))
                           (load4 CV (+ (+ (* key kvdim) off) (* (% sh 32) 4)) f0 f1 f2 f3)
                           (store-shared SV (* sh 4) f0)
                           (store-shared SV (+ (* sh 4) 1) f1)
                           (store-shared SV (+ (* sh 4) 2) f2)
                           (store-shared SV (+ (* sh 4) 3) f3))
                         (barrier)
                         ,@(nreverse loads)
                         ,@(nreverse uses)
                         (barrier))
                       ,@(nreverse out)))))
      nelisp-gpu-kernels)

;; The last valid row of a chunk, for the head.
(push (cons 'pick-row
            '(:buffers (X LAST Y) :push (n) :local-size 64
              :body ((declare i :uint (gid-x))
                     (when (< i n)
                       (store (aref Y i) (aref X (+ (* (uint (aref LAST 0)) n) i)))))))
      nelisp-gpu-kernels)

;; Attention of one new row in one dispatch, a workgroup per head: the scores of
;; the POS+1 keys, their softmax by blocks of 32 as in `gqa-block-*', and the
;; context.  Scores and weights stay in shared memory, so MAXSEQ is at most 4096
;; and HD at most 128.  Dispatch HEADS groups.
(push (cons 'decode-gqa-attend
            '(:buffers (Q CK CV POS C) :push (heads kvheads hd maxseq) :local-size 128
              :shared ((SS 4096) (MB 128) (ZB 128))
              :body ((declare lid :uint (lid-x))
                     (declare h :uint (wgid-x))
                     (declare len :uint (+ (uint (aref POS 0)) 1))
                     (declare nb :uint (/ (+ len 31) 32))
                     (declare kvdim :uint (* kvheads hd))
                     (declare off :uint (* (/ h (/ heads kvheads)) hd))
                     (declare qb :uint (* h hd))
                     (for (r 0 (/ (+ len 127) 128))
                       (declare j :uint (+ (* r 128) lid))
                       (when (< j len)
                         (declare kb :uint (+ (* j kvdim) off))
                         (declare acc :float 0.0)
                         (for (t 0 hd)
                           (set acc (+ acc (* (aref Q (+ qb t)) (aref CK (+ kb t))))))
                         (store-shared SS j (/ acc (sqrt (float hd))))))
                     (barrier)
                     (declare lo :uint (* lid 32))
                     (declare hi :uint (+ lo 32))
                     (when (> hi len) (set hi len))
                     (when (< lid nb)
                       (declare bm :float -1.0e30)
                       (for (a lo hi)
                         (declare v :float (aref-shared SS a))
                         (when (> v bm) (set bm v)))
                       (store-shared MB lid bm))
                     (barrier)
                     (declare mx :float -1.0e30)
                     (for (b 0 nb)
                       (when (> (aref-shared MB b) mx) (set mx (aref-shared MB b))))
                     (when (< lid nb)
                       (declare bz :float 0.0)
                       (for (c lo hi)
                         (declare e :float (exp (- (aref-shared SS c) mx)))
                         (store-shared SS c e)
                         (set bz (+ bz e)))
                       (store-shared ZB lid bz))
                     (barrier)
                     (declare z :float 0.0)
                     ;; Short rows sum key by key, as `gqa-rows-softmax' and
                     ;; `decode-gqa-softmax' do; long ones by blocks.
                     (when (> maxseq 512)
                       (for (d 0 nb) (set z (+ z (aref-shared ZB d)))))
                     (when (<= maxseq 512)
                       (when (< lid hd)
                         (for (f 0 len) (set z (+ z (aref-shared SS f))))))
                     (when (< lid hd)
                       (declare sum :float 0.0)
                       (for (i 0 len)
                         (set sum (+ sum (* (/ (aref-shared SS i) z)
                                            (aref CV (+ (+ (* i kvdim) off) lid))))))
                       (store (aref C (+ qb lid)) sum)))))
      nelisp-gpu-kernels)

;; `norm-rows' followed by `rope-half-pos' in the same workgroup.  With COLS
;; non-zero Y is a cache whose row of this position is written.
(push (cons 'norm-rope-rows
            '(:buffers (X G POS Y) :push (n chunk rbase cols) :local-size 256
              :shared ((SQ 256) (S 256) (NY 256))
              :body ((declare lid :uint (lid-x))
                     (declare first :uint (* (wgid-x) n))
                     (declare half :uint (/ n 2))
                     (when (< lid n)
                       (declare t0 :float (aref X (+ first lid)))
                       (store-shared SQ lid (* t0 t0)))
                     (barrier)
                     (when (< (* lid chunk) n)
                       (declare cs :float 0.0)
                       (for (j (* lid chunk) (+ (* lid chunk) chunk))
                         (set cs (+ cs (aref-shared SQ j))))
                       (store-shared S lid cs))
                     (barrier)
                     (when (< lid n)
                       (declare ss :float 0.0)
                       (for (k 0 (/ n chunk)) (set ss (+ ss (aref-shared S k))))
                       (store-shared NY lid
                                     (* (* (aref X (+ first lid))
                                           (/ 1.0 (sqrt (+ (/ ss (float n)) 0.000001))))
                                        (aref G lid))))
                     (barrier)
                     (when (< lid half)
                       (declare at :uint (+ (* (uint (aref POS 0)) cols) first))
                       (declare ex :float (/ (* 2.0 (float lid)) (float n)))
                       (declare theta :float (/ (aref POS 0) (pow (bitcast-f rbase) ex)))
                       (declare c :float (cos theta))
                       (declare s :float (sin theta))
                       (declare a0 :float (aref-shared NY lid))
                       (declare a1 :float (aref-shared NY (+ lid half)))
                       (store (aref Y (+ at lid)) (- (* a0 c) (* a1 s)))
                       (store (aref Y (+ at (+ lid half))) (+ (* a1 c) (* a0 s)))))))
      nelisp-gpu-kernels)

;; The id in R becomes the next step's token, one position further on.
(push (cons 'decode-advance
            '(:buffers (R TOK POS) :push (n) :local-size 64
              :body ((declare i :uint (gid-x))
                     (when (< i n)
                       (store (aref TOK 0) (aref R 0))
                       (store (aref POS 0) (+ (aref POS 0) 1.0))))))
      nelisp-gpu-kernels)

;; Two-stage argmax: the first of equal maxima wins, as on the CPU.
(push (cons 'argmax-chunks
            '(:buffers (X V I) :push (n chunk) :local-size 64
              :body ((declare c :uint (gid-x))
                     (when (< (* c chunk) n)
                       (declare lo :uint (* c chunk))
                       (declare hi :uint (+ lo chunk))
                       (when (> hi n) (set hi n))
                       (declare best :float (aref X lo))
                       (declare bi :uint lo)
                       (for (j lo hi)
                         (declare v :float (aref X j))
                         (when (> v best) (set best v) (set bi j)))
                       (store (aref V c) best)
                       (store (aref I c) (float bi))))))
      nelisp-gpu-kernels)
;; OUT = (index, value).
(push (cons 'argmax-final
            '(:buffers (V I OUT) :push (m) :local-size 64
              :body ((declare idx :uint (gid-x))
                     (when (= idx 0)
                       (declare best :float (aref V 0))
                       (declare bi :float (aref I 0))
                       (for (j 1 m)
                         (declare v :float (aref V j))
                         (when (> v best) (set best v) (set bi (aref I j))))
                       (store (aref OUT 0) bi)
                       (store (aref OUT 1) best)))))
      nelisp-gpu-kernels)

(defun nelisp-gpu-kernel-spec (name)
  (or (cdr (assq name nelisp-gpu-kernels))
      (error "nelisp-gpu: no kernel %S" name)))

(defun nelisp-gpu-write-kernel (name path)
  "Compile kernel NAME (symbol) to SPIR-V at PATH."
  (nelisp-gpu-compile-to-file (nelisp-gpu-kernel-spec name) path))

;; Batch entry: emacs --batch ... -f nelisp-gpu-batch-write NAME PATH
(defun nelisp-gpu-batch-write ()
  (let ((name (intern (nth 0 command-line-args-left)))
        (path (nth 1 command-line-args-left)))
    (setq command-line-args-left nil)   ; consume so Emacs does not visit them
    (nelisp-gpu-write-kernel name path)
    (message "wrote %s -> %s" name path)))

(provide 'nelisp-gpu-kernels)
;;; nelisp-gpu-kernels.el ends here

(push (cons 'matmul-reg '(:buffers (A B C) :push (M K N) :local-size 64 :body ((declare idx :uint (gid-x)) (declare bpr :uint (/ (+ N 3) 4)) (declare brow :uint (* (/ idx bpr) 4)) (declare bcol :uint (* (% idx bpr) 4)) (when (< brow M) (declare acc00 :float 0.0) (declare acc01 :float 0.0) (declare acc02 :float 0.0) (declare acc03 :float 0.0) (declare acc10 :float 0.0) (declare acc11 :float 0.0) (declare acc12 :float 0.0) (declare acc13 :float 0.0) (declare acc20 :float 0.0) (declare acc21 :float 0.0) (declare acc22 :float 0.0) (declare acc23 :float 0.0) (declare acc30 :float 0.0) (declare acc31 :float 0.0) (declare acc32 :float 0.0) (declare acc33 :float 0.0) (for (k 0 K) (declare a0 :float (aref A (+ (* (+ brow 0) K) k))) (declare a1 :float (aref A (+ (* (+ brow 1) K) k))) (declare a2 :float (aref A (+ (* (+ brow 2) K) k))) (declare a3 :float (aref A (+ (* (+ brow 3) K) k))) (declare b0 :float (aref B (+ (* k N) (+ bcol 0)))) (declare b1 :float (aref B (+ (* k N) (+ bcol 1)))) (declare b2 :float (aref B (+ (* k N) (+ bcol 2)))) (declare b3 :float (aref B (+ (* k N) (+ bcol 3)))) (set acc00 (+ acc00 (* a0 b0))) (set acc01 (+ acc01 (* a0 b1))) (set acc02 (+ acc02 (* a0 b2))) (set acc03 (+ acc03 (* a0 b3))) (set acc10 (+ acc10 (* a1 b0))) (set acc11 (+ acc11 (* a1 b1))) (set acc12 (+ acc12 (* a1 b2))) (set acc13 (+ acc13 (* a1 b3))) (set acc20 (+ acc20 (* a2 b0))) (set acc21 (+ acc21 (* a2 b1))) (set acc22 (+ acc22 (* a2 b2))) (set acc23 (+ acc23 (* a2 b3))) (set acc30 (+ acc30 (* a3 b0))) (set acc31 (+ acc31 (* a3 b1))) (set acc32 (+ acc32 (* a3 b2))) (set acc33 (+ acc33 (* a3 b3)))) (store (aref C (+ (* (+ brow 0) N) (+ bcol 0))) acc00) (store (aref C (+ (* (+ brow 0) N) (+ bcol 1))) acc01) (store (aref C (+ (* (+ brow 0) N) (+ bcol 2))) acc02) (store (aref C (+ (* (+ brow 0) N) (+ bcol 3))) acc03) (store (aref C (+ (* (+ brow 1) N) (+ bcol 0))) acc10) (store (aref C (+ (* (+ brow 1) N) (+ bcol 1))) acc11) (store (aref C (+ (* (+ brow 1) N) (+ bcol 2))) acc12) (store (aref C (+ (* (+ brow 1) N) (+ bcol 3))) acc13) (store (aref C (+ (* (+ brow 2) N) (+ bcol 0))) acc20) (store (aref C (+ (* (+ brow 2) N) (+ bcol 1))) acc21) (store (aref C (+ (* (+ brow 2) N) (+ bcol 2))) acc22) (store (aref C (+ (* (+ brow 2) N) (+ bcol 3))) acc23) (store (aref C (+ (* (+ brow 3) N) (+ bcol 0))) acc30) (store (aref C (+ (* (+ brow 3) N) (+ bcol 1))) acc31) (store (aref C (+ (* (+ brow 3) N) (+ bcol 2))) acc32) (store (aref C (+ (* (+ brow 3) N) (+ bcol 3))) acc33))))) nelisp-gpu-kernels)

;; --- glue kernels for attention-block fusion -------------------------
(push (cons 'transpose
            '(:buffers (A C) :push (R Co) :local-size 64
              :body ((declare idx :uint (gid-x))
                     (when (< idx (* R Co))
                       (declare i :uint (/ idx Co))
                       (declare j :uint (% idx Co))
                       (store (aref C (+ (* j R) i)) (aref A idx))))))
      nelisp-gpu-kernels)

(push (cons 'scale
            '(:buffers (A S C) :push (n) :local-size 64
              :body ((declare i :uint (gid-x))
                     (when (< i n)
                       (store (aref C i) (* (aref A i) (aref S 0)))))))
      nelisp-gpu-kernels)

(push (cons 'causal-mask
            '(:buffers (S) :push (Nn) :local-size 64
              :body ((declare idx :uint (gid-x))
                     (when (< idx (* Nn Nn))
                       (declare i :uint (/ idx Nn))
                       (declare j :uint (% idx Nn))
                       (when (> j i) (store (aref S idx) -1.0e30))))))
      nelisp-gpu-kernels)

(push (cons 'slice-cols
            '(:buffers (A C) :push (seq dim hd c0) :local-size 64
              :body ((declare idx :uint (gid-x))
                     (when (< idx (* seq hd))
                       (declare i :uint (/ idx hd))
                       (declare j :uint (% idx hd))
                       (store (aref C idx) (aref A (+ (+ (* i dim) c0) j)))))))
      nelisp-gpu-kernels)

(push (cons 'set-cols
            '(:buffers (D S) :push (seq dim hd c0) :local-size 64
              :body ((declare idx :uint (gid-x))
                     (when (< idx (* seq hd))
                       (declare i :uint (/ idx hd))
                       (declare j :uint (% idx hd))
                       (store (aref D (+ (+ (* i dim) c0) j)) (aref S idx))))))
      nelisp-gpu-kernels)

;; A^T B: C[m,n] = sum_k A[k,m]*B[k,n]  (A is K x M, B is K x N).  Lets a linear's
;; weight-gradient dW = g^T x be one dispatch (no separate transpose + buffer).
(push (cons 'matmul-at
            '(:buffers (A B C) :push (M K N) :local-size 64
              :body ((declare idx :uint (gid-x))
                     (when (< idx (* M N))
                       (declare m :uint (/ idx N)) (declare nn :uint (% idx N))
                       (declare acc :float 0.0)
                       (for (k 0 K) (set acc (+ acc (* (aref A (+ (* k M) m)) (aref B (+ (* k N) nn))))))
                       (store (aref C idx) acc)))))
      nelisp-gpu-kernels)
;; Fused SwiGLU gate: C[i] = silu(A[i]) * B[i].
(push (cons 'silu-mul
            '(:buffers (A B C) :push (n) :local-size 64
              :body ((declare i :uint (gid-x))
                     (when (< i n)
                       (declare a :float (aref A i)) (declare sg :float (/ 1.0 (+ 1.0 (exp (- 0.0 a)))))
                       (store (aref C i) (* (* a sg) (aref B i)))))))
      nelisp-gpu-kernels)
;; Fused SwiGLU gate backward: DA = G*B*silu'(A); DB = G*silu(A).
(push (cons 'silu-mul-bwd
            '(:buffers (G A B DA DB) :push (n) :local-size 64
              :body ((declare i :uint (gid-x))
                     (when (< i n)
                       (declare a :float (aref A i)) (declare sg :float (/ 1.0 (+ 1.0 (exp (- 0.0 a)))))
                       (declare g :float (aref G i))
                       (store (aref DA i) (* (* g (aref B i)) (* sg (+ 1.0 (* a (- 1.0 sg))))))
                       (store (aref DB i) (* g (* a sg)))))))
      nelisp-gpu-kernels)

;; --- fused multi-head attention (all heads in one dispatch each) ------
;; scores S[h,i,j] (laid out (heads*seq) x seq) = (1/sqrt(hd)) * <q_i^h, k_j^kv>
;; with the causal mask folded in (-inf for j>i).  GQA: kv head = h/grp.
(push (cons 'attn-scores
            '(:buffers (Q K S) :push (seq dim heads kvheads) :local-size 64
              :body ((declare idx :uint (gid-x))
                     (declare hd :uint (/ dim heads)) (declare grp :uint (/ heads kvheads)) (declare kvdim :uint (* kvheads hd))
                     (when (< idx (* (* heads seq) seq))
                       (declare h :uint (/ idx (* seq seq))) (declare rem :uint (% idx (* seq seq)))
                       (declare i :uint (/ rem seq)) (declare j :uint (% rem seq))
                       (when (> j i) (store (aref S idx) -1.0e30))
                       (when (< j (+ i 1))
                         (declare kvh :uint (/ h grp))
                         (declare qb :uint (+ (* i dim) (* h hd))) (declare kb :uint (+ (* j kvdim) (* kvh hd)))
                         (declare acc :float 0.0)
                         (for (t 0 hd) (set acc (+ acc (* (aref Q (+ qb t)) (aref K (+ kb t))))))
                         (store (aref S idx) (* acc (/ 1.0 (sqrt (float hd))))))))))
      nelisp-gpu-kernels)
;; context C[i, h*hd+t] (seq x dim) = sum_j P[h,i,j] * V[j, kvh*hd+t].
(push (cons 'attn-context
            '(:buffers (P V C) :push (seq dim heads kvheads) :local-size 64
              :body ((declare idx :uint (gid-x))
                     (declare hd :uint (/ dim heads)) (declare grp :uint (/ heads kvheads)) (declare kvdim :uint (* kvheads hd))
                     (when (< idx (* seq dim))
                       (declare i :uint (/ idx dim)) (declare c :uint (% idx dim))
                       (declare h :uint (/ c hd)) (declare t :uint (% c hd)) (declare kvh :uint (/ h grp))
                       (declare pb :uint (+ (* h (* seq seq)) (* i seq)))
                       (declare acc :float 0.0)
                       (for (j 0 seq) (set acc (+ acc (* (aref P (+ pb j)) (aref V (+ (* j kvdim) (+ (* kvh hd) t)))))))
                       (store (aref C idx) acc)))))
      nelisp-gpu-kernels)
;; dQ[i,h*hd+t] = (1/sqrt(hd)) * sum_j DS[h,i,j] * K[j,kvh*hd+t].
(push (cons 'attn-sc-dq
            '(:buffers (DS K DQ) :push (seq dim heads kvheads) :local-size 64
              :body ((declare idx :uint (gid-x))
                     (declare hd :uint (/ dim heads)) (declare grp :uint (/ heads kvheads)) (declare kvdim :uint (* kvheads hd))
                     (when (< idx (* seq dim))
                       (declare i :uint (/ idx dim)) (declare c :uint (% idx dim))
                       (declare h :uint (/ c hd)) (declare t :uint (% c hd)) (declare kvh :uint (/ h grp))
                       (declare sb :uint (+ (* h (* seq seq)) (* i seq)))
                       (declare acc :float 0.0)
                       (for (j 0 seq) (set acc (+ acc (* (aref DS (+ sb j)) (aref K (+ (* j kvdim) (+ (* kvh hd) t)))))))
                       (store (aref DQ idx) (* acc (/ 1.0 (sqrt (float hd)))))))))
      nelisp-gpu-kernels)
;; dK[j,kvh*hd+t] = (1/sqrt(hd)) * sum_{h in kvh's group} sum_i DS[h,i,j] * Q[i,h*hd+t].
(push (cons 'attn-sc-dk
            '(:buffers (DS Q DK) :push (seq dim heads kvheads) :local-size 64
              :body ((declare idx :uint (gid-x))
                     (declare hd :uint (/ dim heads)) (declare grp :uint (/ heads kvheads)) (declare kvdim :uint (* kvheads hd))
                     (when (< idx (* seq kvdim))
                       (declare j :uint (/ idx kvdim)) (declare rem :uint (% idx kvdim))
                       (declare kvh :uint (/ rem hd)) (declare t :uint (% rem hd)) (declare h0 :uint (* kvh grp))
                       (declare acc :float 0.0)
                       (for (hh 0 grp)
                         (declare h :uint (+ h0 hh)) (declare sb :uint (+ (* h (* seq seq)) j)) (declare qb :uint (+ (* h hd) t))
                         (for (i 0 seq) (set acc (+ acc (* (aref DS (+ sb (* i seq))) (aref Q (+ (* i dim) qb)))))))
                       (store (aref DK idx) (* acc (/ 1.0 (sqrt (float hd)))))))))
      nelisp-gpu-kernels)
;; dP[h,i,j] = sum_t DC[i,h*hd+t] * V[j,kvh*hd+t].
(push (cons 'attn-ctx-dp
            '(:buffers (DC V DP) :push (seq dim heads kvheads) :local-size 64
              :body ((declare idx :uint (gid-x))
                     (declare hd :uint (/ dim heads)) (declare grp :uint (/ heads kvheads)) (declare kvdim :uint (* kvheads hd))
                     (when (< idx (* (* heads seq) seq))
                       (declare h :uint (/ idx (* seq seq))) (declare rem :uint (% idx (* seq seq)))
                       (declare i :uint (/ rem seq)) (declare j :uint (% rem seq)) (declare kvh :uint (/ h grp))
                       (declare cb :uint (+ (* i dim) (* h hd))) (declare vb :uint (+ (* j kvdim) (* kvh hd)))
                       (declare acc :float 0.0)
                       (for (t 0 hd) (set acc (+ acc (* (aref DC (+ cb t)) (aref V (+ vb t))))))
                       (store (aref DP idx) acc)))))
      nelisp-gpu-kernels)
;; dV[j,kvh*hd+t] = sum_{h in kvh's group} sum_i DC[i,h*hd+t] * P[h,i,j].
(push (cons 'attn-ctx-dv
            '(:buffers (DC P DV) :push (seq dim heads kvheads) :local-size 64
              :body ((declare idx :uint (gid-x))
                     (declare hd :uint (/ dim heads)) (declare grp :uint (/ heads kvheads)) (declare kvdim :uint (* kvheads hd))
                     (when (< idx (* seq kvdim))
                       (declare j :uint (/ idx kvdim)) (declare rem :uint (% idx kvdim))
                       (declare kvh :uint (/ rem hd)) (declare t :uint (% rem hd)) (declare h0 :uint (* kvh grp))
                       (declare acc :float 0.0)
                       (for (hh 0 grp)
                         (declare h :uint (+ h0 hh)) (declare pb :uint (+ (* h (* seq seq)) j)) (declare cb :uint (+ (* h hd) t))
                         (for (i 0 seq) (set acc (+ acc (* (aref DC (+ (* i dim) cb)) (aref P (+ pb (* i seq))))))))
                       (store (aref DV idx) acc)))))
      nelisp-gpu-kernels)

;; --- KV-cache incremental decode (single token, runtime position POS[0]) ----
;; RoPE a single row X (1 x cols) at runtime position POS[0], using cos/sin tables
;; CO/SI (max_seq x hd/2) indexed by that position.  SG[0] = +1 (sign).
(push (cons 'decode-rope
            '(:buffers (X CO SI SG POS C) :push (cols heads) :local-size 64
              :body ((declare idx :uint (gid-x))
                     (declare hd :uint (/ cols heads)) (declare half :uint (/ hd 2))
                     (when (< idx (* heads half))
                       (declare m :uint (% idx half)) (declare h :uint (/ idx half))
                       (declare pos :uint (uint (aref POS 0))) (declare ci :uint (+ (* pos half) m))
                       (declare cc :float (aref CO ci)) (declare ss :float (* (aref SI ci) (aref SG 0)))
                       (declare b0 :uint (* h hd)) (declare i0 :uint (+ b0 (* 2 m))) (declare i1 :uint (+ i0 1))
                       (declare a0 :float (aref X i0)) (declare a1 :float (aref X i1))
                       (store (aref C i0) (- (* a0 cc) (* a1 ss)))
                       (store (aref C i1) (+ (* a0 ss) (* a1 cc)))))))
      nelisp-gpu-kernels)
;; Append a (kvdim) vector SRC into CACHE at row POS[0] (CACHE persists resident).
(push (cons 'cache-append
            '(:buffers (SRC POS CACHE) :push (kvdim) :local-size 64
              :body ((declare idx :uint (gid-x))
                     (when (< idx kvdim)
                       (declare pos :uint (uint (aref POS 0)))
                       (store (aref CACHE (+ (* pos kvdim) idx)) (aref SRC idx))))))
      nelisp-gpu-kernels)
;; Single-query causal attention over the cache CK/CV (max_seq x kvdim) for
;; positions 0..POS[0], GQA (kv head = h/grp).  C (1 x dim) = context.
(push (cons 'decode-attn
            '(:buffers (Q CK CV POS C) :push (dim heads kvheads) :local-size 64
              :body ((declare idx :uint (gid-x))
                     (declare hd :uint (/ dim heads)) (declare grp :uint (/ heads kvheads)) (declare kvdim :uint (* kvheads hd))
                     (when (< idx dim)
                       (declare h :uint (/ idx hd)) (declare t :uint (% idx hd)) (declare kvh :uint (/ h grp))
                       (declare pos :uint (uint (aref POS 0))) (declare len :uint (+ pos 1))
                       (declare c0q :uint (* h hd)) (declare coef :float (/ 1.0 (sqrt (float hd))))
                       (declare mx :float -1.0e30)
                       (for (j 0 len)
                         (declare kb :uint (+ (* j kvdim) (* kvh hd))) (declare acc :float 0.0)
                         (for (tt 0 hd) (set acc (+ acc (* (aref Q (+ c0q tt)) (aref CK (+ kb tt))))))
                         (declare s :float (* acc coef)) (when (> s mx) (set mx s)))
                       (declare z :float 0.0) (declare ctx :float 0.0)
                       (for (j 0 len)
                         (declare kb :uint (+ (* j kvdim) (* kvh hd))) (declare acc :float 0.0)
                         (for (tt 0 hd) (set acc (+ acc (* (aref Q (+ c0q tt)) (aref CK (+ kb tt))))))
                         (declare e :float (exp (- (* acc coef) mx)))
                         (set z (+ z e))
                         (set ctx (+ ctx (* e (aref CV (+ (+ (* j kvdim) (* kvh hd)) t))))))
                       (store (aref C idx) (/ ctx z))))))
      nelisp-gpu-kernels)

;; --- batched (B-sequence) decode: B rows, one shared position POS[0] -------
;; RoPE B rows X (B x cols) all at position POS[0].
(push (cons 'decode-rope-b
            '(:buffers (X CO SI SG POS C) :push (B cols heads) :local-size 64
              :body ((declare idx :uint (gid-x))
                     (declare hd :uint (/ cols heads)) (declare half :uint (/ hd 2)) (declare rh :uint (* heads half))
                     (when (< idx (* B rh))
                       (declare bb :uint (/ idx rh)) (declare rem :uint (% idx rh))
                       (declare m :uint (% rem half)) (declare h :uint (/ rem half))
                       (declare pos :uint (uint (aref POS 0))) (declare ci :uint (+ (* pos half) m))
                       (declare cc :float (aref CO ci)) (declare ss :float (* (aref SI ci) (aref SG 0)))
                       (declare b0 :uint (+ (* bb cols) (* h hd))) (declare i0 :uint (+ b0 (* 2 m))) (declare i1 :uint (+ i0 1))
                       (declare a0 :float (aref X i0)) (declare a1 :float (aref X i1))
                       (store (aref C i0) (- (* a0 cc) (* a1 ss)))
                       (store (aref C i1) (+ (* a0 ss) (* a1 cc)))))))
      nelisp-gpu-kernels)
;; Append B rows SRC (B x kvdim) into B per-sequence caches at row POS[0].
;; CACHE is (B x maxseq x kvdim); sequence b's row pos at (b*maxseq+pos)*kvdim.
(push (cons 'cache-append-b
            '(:buffers (SRC POS CACHE) :push (B kvdim maxseq) :local-size 64
              :body ((declare idx :uint (gid-x))
                     (when (< idx (* B kvdim))
                       (declare bb :uint (/ idx kvdim)) (declare t :uint (% idx kvdim))
                       (declare pos :uint (uint (aref POS 0)))
                       (store (aref CACHE (+ (* (+ (* bb maxseq) pos) kvdim) t)) (aref SRC idx))))))
      nelisp-gpu-kernels)
;; Per-sequence single-query attention: C (B x dim), sequence b attends its own
;; cache CK/CV (B x maxseq x kvdim) over positions 0..POS[0].
(push (cons 'decode-attn-b
            '(:buffers (Q CK CV POS C) :push (B dim heads kvheads maxseq) :local-size 64
              :body ((declare idx :uint (gid-x))
                     (declare hd :uint (/ dim heads)) (declare grp :uint (/ heads kvheads)) (declare kvdim :uint (* kvheads hd))
                     (when (< idx (* B dim))
                       (declare bb :uint (/ idx dim)) (declare c :uint (% idx dim))
                       (declare h :uint (/ c hd)) (declare t :uint (% c hd)) (declare kvh :uint (/ h grp))
                       (declare pos :uint (uint (aref POS 0))) (declare len :uint (+ pos 1))
                       (declare cbase :uint (* (* bb maxseq) kvdim)) (declare c0q :uint (+ (* bb dim) (* h hd)))
                       (declare coef :float (/ 1.0 (sqrt (float hd)))) (declare mx :float -1.0e30)
                       (for (j 0 len)
                         (declare kb :uint (+ cbase (+ (* j kvdim) (* kvh hd)))) (declare acc :float 0.0)
                         (for (tt 0 hd) (set acc (+ acc (* (aref Q (+ c0q tt)) (aref CK (+ kb tt))))))
                         (declare s :float (* acc coef)) (when (> s mx) (set mx s)))
                       (declare z :float 0.0) (declare ctx :float 0.0)
                       (for (j 0 len)
                         (declare kb :uint (+ cbase (+ (* j kvdim) (* kvh hd)))) (declare acc :float 0.0)
                         (for (tt 0 hd) (set acc (+ acc (* (aref Q (+ c0q tt)) (aref CK (+ kb tt))))))
                         (declare e :float (exp (- (* acc coef) mx)))
                         (set z (+ z e))
                         (set ctx (+ ctx (* e (aref CV (+ kb t))))))
                       (store (aref C idx) (/ ctx z))))))
      nelisp-gpu-kernels)

;; --- StreamingLLM bounded decode (attention sink + rolling window) ---------
;; Cache holds NSINK permanent sink slots + WIN rolling slots = cap entries.
;; Slot for stream position pos: pos<nsink ? pos : nsink + ((pos-nsink) mod win).
;; Append a RAW (un-rotated) (kvdim) vector SRC at the ring slot for POS[0].
(push (cons 'cache-append-ring
            '(:buffers (SRC POS CACHE) :push (kvdim nsink win) :local-size 64
              :body ((declare idx :uint (gid-x))
                     (when (< idx kvdim)
                       (declare pos :uint (uint (aref POS 0)))
                       (declare slot :uint pos)
                       (when (>= pos nsink) (set slot (+ nsink (% (- pos nsink) win))))
                       (store (aref CACHE (+ (* slot kvdim) idx)) (aref SRC idx))))))
      nelisp-gpu-kernels)
;; Single-query attention with cache-relative RoPE.  Q/CK are RAW; the query is
;; rotated by its cache-relative position qcrel and each cached key by its
;; cache-relative rank r (CO/SI tables, >= cap rows); V (CV) is never rotated.
;; All of len/start/woff/qcrel are derived in-kernel from POS[0] + nsink/win.
(push (cons 'decode-attn-stream
            '(:buffers (Q CK CV POS CO SI C) :push (dim heads kvheads nsink win) :local-size 64
              :body ((declare idx :uint (gid-x))
                     (declare hd :uint (/ dim heads)) (declare grp :uint (/ heads kvheads))
                     (declare kvdim :uint (* kvheads hd)) (declare half :uint (/ hd 2))
                     (when (< idx dim)
                       (declare h :uint (/ idx hd)) (declare t :uint (% idx hd)) (declare kvh :uint (/ h grp))
                       (declare pos :uint (uint (aref POS 0))) (declare cap :uint (+ nsink win))
                       (declare len :uint (+ pos 1)) (when (> len cap) (set len cap))
                       (declare start :uint nsink) (when (>= pos cap) (set start (+ (- pos win) 1)))
                       (declare woff :uint (% (- start nsink) win))
                       (declare qcrel :uint pos) (when (>= qcrel cap) (set qcrel (- cap 1)))
                       (declare c0q :uint (* h hd)) (declare coef :float (/ 1.0 (sqrt (float hd))))
                       (declare mx :float -1.0e30)
                       (for (r 0 len)
                         (declare slot :uint r) (when (>= r nsink) (set slot (+ nsink (% (+ woff (- r nsink)) win))))
                         (declare kb :uint (+ (* slot kvdim) (* kvh hd))) (declare acc :float 0.0)
                         (for (m 0 half)
                           (declare ci :uint (+ (* r half) m)) (declare cc :float (aref CO ci)) (declare ss :float (aref SI ci))
                           (declare k0 :float (aref CK (+ kb (* 2 m)))) (declare k1 :float (aref CK (+ kb (+ (* 2 m) 1))))
                           (declare kr0 :float (- (* k0 cc) (* k1 ss))) (declare kr1 :float (+ (* k0 ss) (* k1 cc)))
                           (declare qci :uint (+ (* qcrel half) m)) (declare qcc :float (aref CO qci)) (declare qss :float (aref SI qci))
                           (declare q0 :float (aref Q (+ c0q (* 2 m)))) (declare q1 :float (aref Q (+ c0q (+ (* 2 m) 1))))
                           (declare qr0 :float (- (* q0 qcc) (* q1 qss))) (declare qr1 :float (+ (* q0 qss) (* q1 qcc)))
                           (set acc (+ acc (+ (* qr0 kr0) (* qr1 kr1)))))
                         (declare s :float (* acc coef)) (when (> s mx) (set mx s)))
                       (declare z :float 0.0) (declare ctx :float 0.0)
                       (for (r 0 len)
                         (declare slot :uint r) (when (>= r nsink) (set slot (+ nsink (% (+ woff (- r nsink)) win))))
                         (declare kb :uint (+ (* slot kvdim) (* kvh hd))) (declare acc :float 0.0)
                         (for (m 0 half)
                           (declare ci :uint (+ (* r half) m)) (declare cc :float (aref CO ci)) (declare ss :float (aref SI ci))
                           (declare k0 :float (aref CK (+ kb (* 2 m)))) (declare k1 :float (aref CK (+ kb (+ (* 2 m) 1))))
                           (declare kr0 :float (- (* k0 cc) (* k1 ss))) (declare kr1 :float (+ (* k0 ss) (* k1 cc)))
                           (declare qci :uint (+ (* qcrel half) m)) (declare qcc :float (aref CO qci)) (declare qss :float (aref SI qci))
                           (declare q0 :float (aref Q (+ c0q (* 2 m)))) (declare q1 :float (aref Q (+ c0q (+ (* 2 m) 1))))
                           (declare qr0 :float (- (* q0 qcc) (* q1 qss))) (declare qr1 :float (+ (* q0 qss) (* q1 qcc)))
                           (set acc (+ acc (+ (* qr0 kr0) (* qr1 kr1)))))
                         (declare e :float (exp (- (* acc coef) mx))) (set z (+ z e))
                         (declare vidx :uint (+ (* slot kvdim) (+ (* kvh hd) t)))
                         (set ctx (+ ctx (* e (aref CV vidx)))))
                       (store (aref C idx) (/ ctx z))))))
      nelisp-gpu-kernels)

;; --- on-device training kernels (fused forward+backward+SGD) ----------
;; C[i] = (A[i] - B[i]) * S[0].  Used for the scaled MSE gradient dy.
(push (cons 'sub-scale
            '(:buffers (A B S C) :push (n) :local-size 64
              :body ((declare i :uint (gid-x))
                     (when (< i n)
                       (store (aref C i) (* (- (aref A i) (aref B i)) (aref S 0)))))))
      nelisp-gpu-kernels)

;; Column sum: D[o] = sum over rows r<M of G[r*N+o].  Bias gradient.
(push (cons 'colsum
            '(:buffers (G D) :push (M N) :local-size 64
              :body ((declare o :uint (gid-x))
                     (when (< o N)
                       (declare acc :float 0.0)
                       (for (r 0 M) (set acc (+ acc (aref G (+ (* r N) o)))))
                       (store (aref D o) acc)))))
      nelisp-gpu-kernels)

;; GELU backward: D[i] = G[i] * gelu'(H[i])  (tanh-approx derivative).
(push (cons 'gelu-bwd
            '(:buffers (G H D) :push (n) :local-size 64
              :body ((declare i :uint (gid-x))
                     (when (< i n)
                       (declare x :float (aref H i))
                       (declare inner :float (* 0.7978845608 (+ x (* 0.044715 (* x (* x x))))))
                       (declare e :float (exp (* 2.0 inner)))
                       (declare th :float (/ (- e 1.0) (+ e 1.0)))
                       (declare sech2 :float (- 1.0 (* th th)))
                       (declare dudx :float (* 0.7978845608 (+ 1.0 (* 0.134145 (* x x)))))
                       (declare gp :float (+ (* 0.5 (+ 1.0 th)) (* 0.5 (* x (* sech2 dudx)))))
                       (store (aref D i) (* (aref G i) gp))))))
      nelisp-gpu-kernels)

;; In-place SGD with a global-norm clip scale S[0]: W[i] -= L[0]*S[0]*G[i].
(push (cons 'sgd
            '(:buffers (W G L S) :push (n) :local-size 64
              :body ((declare i :uint (gid-x))
                     (when (< i n)
                       (store (aref W i) (- (aref W i) (* (* (aref L 0) (aref S 0)) (aref G i))))))))
      nelisp-gpu-kernels)
;; Accumulate the sum of squares of G into GSQ[0] (single thread; one dispatch per
;; parameter, serialised by the batch barriers -> global grad sum-of-squares).
(push (cons 'sumsq-acc
            '(:buffers (G GSQ) :push (n) :local-size 64
              :body ((declare t :uint (gid-x))
                     (when (< t 1)
                       (declare acc :float 0.0)
                       (for (i 0 n) (declare g :float (aref G i)) (set acc (+ acc (* g g))))
                       (store (aref GSQ 0) (+ (aref GSQ 0) acc))))))
      nelisp-gpu-kernels)
;; Global-norm clip scale: SCALE[0] = min(1, CFG[0] / sqrt(GSQ[0] + 1e-12)).
(push (cons 'clip-scale
            '(:buffers (GSQ CFG SCALE) :push (n) :local-size 64
              :body ((declare t :uint (gid-x))
                     (when (< t 1)
                       (declare s :float (/ (aref CFG 0) (sqrt (+ (aref GSQ 0) 1.0e-12))))
                       (store (aref SCALE 0) 1.0)
                       (when (< s 1.0) (store (aref SCALE 0) s))))))
      nelisp-gpu-kernels)

;; --- BitNet b1.58 ternary weight quantization (QAT, Phase A) ----------
;; ACC[0] += sum |G[i]|  (serial single-thread reduction; mean|W| numerator).
(push (cons 'absmean-acc
            '(:buffers (G ACC) :push (n) :local-size 64
              :body ((declare t :uint (gid-x))
                     (when (< t 1)
                       (declare acc :float 0.0)
                       (for (i 0 n)
                         (declare g :float (aref G i)) (declare a :float g)
                         (when (< g 0.0) (set a (- 0.0 g)))
                         (set acc (+ acc a)))
                       (store (aref ACC 0) (+ (aref ACC 0) acc))))))
      nelisp-gpu-kernels)
;; Per-row int8 activation quant (one thread per row): gamma = max|row|/127,
;; XQ = gamma * clip(round(X/gamma), -127, 127).  round via uint(|q|+0.5) truncation.
(push (cons 'quant-act
            '(:buffers (X XQ) :push (seq cols) :local-size 64
              :body ((declare row :uint (gid-x))
                     (when (< row seq)
                       (declare base :uint (* row cols)) (declare amax :float 0.0)
                       (for (c 0 cols)
                         (declare v :float (aref X (+ base c))) (declare av :float v)
                         (when (< v 0.0) (set av (- 0.0 v))) (when (> av amax) (set amax av)))
                       (declare gamma :float (/ amax 127.0))
                       (for (c 0 cols)
                         (declare v :float (aref X (+ base c))) (declare xq :float 0.0)
                         (when (> gamma 0.0)
                           (declare q :float (/ v gamma)) (declare sgn :float 1.0) (declare aq :float q)
                           (when (< q 0.0) (set sgn -1.0) (set aq (- 0.0 q)))
                           (declare ri :uint (uint (+ aq 0.5))) (declare rf :float (float ri))
                           (when (> rf 127.0) (set rf 127.0))
                           (set xq (* gamma (* sgn rf))))
                         (store (aref XQ (+ base c)) xq))))))
      nelisp-gpu-kernels)
;; Ternary weight: WQ[i] = beta * round(clip(W[i]/beta, -1, 1)), beta = S[0]/n.
;; round+clip to {-1,0,1} is just two thresholds, so no round/floor builtin needed.
(push (cons 'quant-w
            '(:buffers (W S WQ) :push (n) :local-size 64
              :body ((declare idx :uint (gid-x))
                     (when (< idx n)
                       (declare beta :float (/ (aref S 0) (float n)))
                       (declare r :float 0.0)
                       (when (> beta 0.0)
                         (declare q :float (/ (aref W idx) beta))
                         (when (>= q 0.5) (set r 1.0))
                         (when (<= q -0.5) (set r -1.0)))
                       (store (aref WQ idx) (* beta r))))))
      nelisp-gpu-kernels)

;; --- PagedAttention feasibility spike: table-indirected gather/scatter ------
;; The load-bearing unknown for paged KV (docs/design/03) is whether the compiler
;; can emit a DATA-DEPENDENT dynamic index: read a physical block id from a TABLE
;; buffer and use it to index a POOL buffer -- POOL[TABLE[blk]*bs + off].  These
;; two kernels isolate exactly that double indirection (load and store).
;; OUT[blk*bs+off] = POOL[ uint(TABLE[blk]) * bs + off ]   (gather / attn read).
(push (cons 'gather-spike
            '(:buffers (TABLE POOL OUT) :push (n bs) :local-size 64
              :body ((declare idx :uint (gid-x))
                     (when (< idx (* n bs))
                       (declare blk :uint (/ idx bs)) (declare off :uint (% idx bs))
                       (declare phys :uint (uint (aref TABLE blk)))
                       (store (aref OUT idx) (aref POOL (+ (* phys bs) off)))))))
      nelisp-gpu-kernels)
;; POOL[ uint(TABLE[blk]) * bs + off ] = SRC[blk*bs+off]   (scatter / cache append).
(push (cons 'scatter-spike
            '(:buffers (TABLE SRC POOL) :push (n bs) :local-size 64
              :body ((declare idx :uint (gid-x))
                     (when (< idx (* n bs))
                       (declare blk :uint (/ idx bs)) (declare off :uint (% idx bs))
                       (declare phys :uint (uint (aref TABLE blk)))
                       (store (aref POOL (+ (* phys bs) off)) (aref SRC idx))))))
      nelisp-gpu-kernels)

;; --- DP4A feasibility spike: hardware int8 4-lane dot product ---------------
;; Each uint32 holds four int8 lanes; we carry it as two f32 halves (each a
;; 0..65535 integer value, exact in f32) and rebuild it in-kernel as
;; lo + hi*65536, then OpSDot (signed 4x8 packed) gives the int dot product.
;; This de-risks the compiler's OpSDot + DotProduct capability + signed-int path.
(push (cons 'dp4a-dot
            '(:buffers (ALO AHI BLO BHI OUT) :push (n) :local-size 64
              :body ((declare i :uint (gid-x))
                     (when (< i n)
                       (declare apk :uint (+ (uint (aref ALO i)) (* (uint (aref AHI i)) 65536)))
                       (declare bpk :uint (+ (uint (aref BLO i)) (* (uint (aref BHI i)) 65536)))
                       (declare d :int (sdot apk bpk))
                       (store (aref OUT i) (float d))))))
      nelisp-gpu-kernels)

;; DP4A int8 matmul: Y(seq x out) = BIAS + BETA[0]*GAMMA[s] * sum_lanes(int8_a*int8_w).
;; Activations int8 (per-row GAMMA) and ternary weights int8, each carried as 4
;; lanes/group in two f32 halves (lo+hi*65536); the inner loop is in/4 OpSDot
;; calls (hardware DP4A), 4 MACs per instruction -- the compute win over f32.
(push (cons 'bitlinear-dp4a
            '(:buffers (ALO AHI WLO WHI BIAS BETA GAMMA Y) :push (seq out ng) :local-size 64
              :body ((declare idx :uint (gid-x))
                     (when (< idx (* seq out))
                       (declare s :uint (/ idx out)) (declare o :uint (% idx out))
                       (declare ab :uint (* s ng)) (declare wb :uint (* o ng)) (declare acc :int 0)
                       (for (g 0 ng)
                         (declare apk :uint (+ (uint (aref ALO (+ ab g))) (* (uint (aref AHI (+ ab g))) 65536)))
                         (declare wpk :uint (+ (uint (aref WLO (+ wb g))) (* (uint (aref WHI (+ wb g))) 65536)))
                         (set acc (+ acc (sdot apk wpk))))
                       (store (aref Y idx) (+ (aref BIAS o) (* (* (aref BETA 0) (aref GAMMA s)) (float acc))))))))
      nelisp-gpu-kernels)

;; DP4A with 1 f32 per 4 lanes (bitcast): four int8 lanes are packed into the 32
;; bits of one f32 (uploaded verbatim); the kernel bit-casts it back to a uint32
;; and OpSDots.  1 byte/weight (4x less than f32) AND hardware DP4A -- memory and
;; compute together (vs the 2-f32 carry's 2 bytes/weight).
(push (cons 'bitlinear-dp4a-1f
            '(:buffers (AP WP BIAS BETA GAMMA Y) :push (seq out ng) :local-size 64
              :body ((declare idx :uint (gid-x))
                     (when (< idx (* seq out))
                       (declare s :uint (/ idx out)) (declare o :uint (% idx out))
                       (declare ab :uint (* s ng)) (declare wb :uint (* o ng)) (declare acc :int 0)
                       (for (g 0 ng)
                         (declare apk :uint (bitcast-u (aref AP (+ ab g))))
                         (declare wpk :uint (bitcast-u (aref WP (+ wb g))))
                         (set acc (+ acc (sdot apk wpk))))
                       (store (aref Y idx) (+ (aref BIAS o) (* (* (aref BETA 0) (aref GAMMA s)) (float acc))))))))
      nelisp-gpu-kernels)

;; Per-output-row weight scales.  A sibling of `bitlinear-dp4a-1f' rather than a
;; re-index of it: that kernel's BETA is read as BETA[0] and its callers in
;; nl-llm-bitnet.el pass a ONE-element buffer, so indexing it by the output row
;; would read past the end of the ternary path's uploads.  Imported weights are
;; quantized per row -- a single scale is set by the largest row and wastes most
;; of the int8 range on the others -- so they need BETA of length `out'.
(push (cons 'bitlinear-dp4a-rows
            '(:buffers (AP WP BIAS BETA GAMMA Y) :push (seq out ng) :local-size 64
              :body ((declare idx :uint (gid-x))
                     (when (< idx (* seq out))
                       (declare s :uint (/ idx out)) (declare o :uint (% idx out))
                       (declare ab :uint (* s ng)) (declare wb :uint (* o ng)) (declare acc :int 0)
                       (for (g 0 ng)
                         (declare apk :uint (bitcast-u (aref AP (+ ab g))))
                         (declare wpk :uint (bitcast-u (aref WP (+ wb g))))
                         (set acc (+ acc (sdot apk wpk))))
                       (store (aref Y idx) (+ (aref BIAS o) (* (* (aref BETA o) (aref GAMMA s)) (float acc))))))))
      nelisp-gpu-kernels)

;; One position of the gated delta rule, for every head at once.
;;
;;   S  <- g_t S
;;   m  <- S' k~
;;   d  <- beta_t (v - m)
;;   S  <- S + k~ (x) d
;;   o  <- S' q~
;;
;; The recurrence is sequential in t and completely parallel in everything
;; else: for a fixed head and a fixed output dimension j, the whole update
;; touches only column j of that head's state.  So a thread owns a column,
;; there is no sharing between threads within a position, and the caller
;; dispatches this once per position with T as a push constant while the
;; state stays in a tmp slot across the batch.
;;
;; S is [head][i][j], Q and K are [t][head][i], V and OUT are [t][head][j].
;; Reading and writing S in the same thread is safe because the column a
;; thread touches is its own.
(push (cons 'gdn-step
            '(:buffers (S Q K V G B OUT) :push (nv dk dv t) :local-size 64
              :body ((declare idx :uint (gid-x))
                     (when (< idx (* nv dv))
                       (declare h :uint (/ idx dv))
                       (declare j :uint (% idx dv))
                       (declare sb :uint (+ (* h (* dk dv)) j))
                       (declare qb :uint (* (+ (* t nv) h) dk))
                       (declare vb :uint (+ (* (+ (* t nv) h) dv) j))
                       (declare gv :float (aref G (+ (* t nv) h)))
                       (declare bv :float (aref B (+ (* t nv) h)))
                       (declare mem :float 0.0)
                       (for (i 0 dk)
                         (declare p :uint (+ sb (* i dv)))
                         (declare sv :float (* (aref S p) gv))
                         (store (aref S p) sv)
                         (set mem (+ mem (* sv (aref K (+ qb i))))))
                       (declare d :float (* bv (- (aref V vb) mem)))
                       (declare o :float 0.0)
                       (for (i 0 dk)
                         (declare p :uint (+ sb (* i dv)))
                         (declare sv :float (+ (aref S p) (* (aref K (+ qb i)) d)))
                         (store (aref S p) sv)
                         (set o (+ o (* sv (aref Q (+ qb i))))))
                       (store (aref OUT vb) o)))))
      nelisp-gpu-kernels)

;; Ternary weights: sixteen two-bit fields per word, one scale per 128 columns.
;;
;; No DP4A here, and that is the point rather than an omission.  The weight is
;; -1, 0 or +1, so the product is a float add or subtract and there is nothing
;; for an int8 dot product to accelerate; taking the activation as float
;; instead of packing it to int8 costs an instruction per weight and removes
;; the activation quantization entirely, which is the only lossy step left in
;; this path once the weights stop being requantized.  Against the int8 kernel
;; it reads a quarter of the bytes.
;;
;; The scale is per 128-column block, so the accumulator flushes at block
;; boundaries -- eight words of sixteen fields each.  `sh' walks the fields by
;; multiplying by four, which keeps the shift out of the inner loop.
(push (cons 'ternary-rows
            '(:buffers (X WP BIAS BETA Y) :push (seq out cols nblk wng)
              :local-size 64
              :body ((declare idx :uint (gid-x))
                     (when (< idx (* seq out))
                       (declare s :uint (/ idx out))
                       (declare o :uint (% idx out))
                       (declare xb :uint (* s cols))
                       (declare wb :uint (* o wng))
                       (declare acc :float 0.0)
                       (for (b 0 nblk)
                         (declare bacc :float 0.0)
                         (for (w 0 8)
                           (declare wi :uint (+ (* b 8) w))
                           (when (< wi wng)
                             (declare wpk :uint (bitcast-u (aref WP (+ wb wi))))
                             ;; Field f lives in bits 2f..2f+1, so shifting it
                             ;; up to the sign bit and back down arithmetically
                             ;; both selects and sign-extends it: 00 -> 0,
                             ;; 01 -> +1, 11 -> -1.  The obvious spelling --
                             ;; divide by a running power of four -- costs a
                             ;; 32-bit OpUDiv with a variable divisor per field,
                             ;; and there are COLS of them per output element.
                             (declare sh :uint 30)
                             (for (f 0 16)
                               (declare i :uint (+ (* wi 16) f))
                               (when (< i cols)
                                 (declare sv :float
                                          (float (>>s (bitcast-i (<< wpk sh)) 30)))
                                 (set bacc (+ bacc (* sv (aref X (+ xb i))))))
                               (set sh (- sh 2)))))
                         (set acc (+ acc (* (aref BETA (+ (* o nblk) b)) bacc))))
                       (store (aref Y idx) (+ (aref BIAS o) acc))))))
      nelisp-gpu-kernels)

;; The transpose of `ternary-rows': X = W^T . G, with the scale read per
;; (output row, input block) rather than per output row.
(push (cons 'ternary-rows-t
            '(:buffers (WP BETA G X) :push (out cols nblk wng seq)
              :local-size 64
              :body ((declare idx :uint (gid-x))
                     (when (< idx (* seq cols))
                       (declare p :uint (/ idx cols))
                       (declare i :uint (% idx cols))
                       (declare b :uint (/ i 128))
                       (declare wi :uint (/ i 16))
                       (declare fd :uint (% i 16))
                       ;; Was a loop of FD multiplications to build a divisor,
                       ;; per thread, before the first weight was even read.
                       (declare sh :uint (- 30 (* 2 fd)))
                       (declare gb :uint (* p out))
                       (declare acc :float 0.0)
                       (for (o 0 out)
                         (declare wpk :uint (bitcast-u (aref WP (+ (* o wng) wi))))
                         (declare sv :float
                                  (float (>>s (bitcast-i (<< wpk sh)) 30)))
                         (set acc (+ acc (* sv (* (aref BETA (+ (* o nblk) b))
                                                  (aref G (+ gb o)))))))
                       (store (aref X idx) acc)))))
      nelisp-gpu-kernels)

;; The transpose of `bitlinear-dp4a-rows': X = W^T . (BETA * G), for a weight
;; stored row-major with four int8 lanes per word and a scale per output row.
;; This is the gradient of a linear with respect to its input, which a frozen
;; quantized base still has to supply -- "frozen" means untrained, not unused.
;;
;; One thread per input column, which is the awkward direction: column i lives
;; in word i/4, lane i%4 of every row, so each thread strides down the weight
;; instead of along it.  DP4A does not apply, because BETA varies per row and
;; multiplies each term, so the accumulation is float rather than int32.
;;
;; The lane is extracted with integer division and remainder -- the DSL has no
;; shifts -- and sign-extended without a branch: (b + 128) % 256 - 128 maps
;; 0..127 to itself and 128..255 to -128..-1.
;; SEQ gradients at once, laid out as SEQ x OUT in G and SEQ x COLS in X.  The
;; weight is read once per thread either way, so a batch of positions costs one
;; dispatch instead of SEQ of them -- which matters because the caller pays a
;; round trip and an Elisp-side float encoding of G per call, not just a kernel.
;; SEQ = 1 is exactly the old kernel.
(push (cons 'dp4a-rows-t
            '(:buffers (WP BETA G X) :push (out cols ng seq) :local-size 64
              :body ((declare idx :uint (gid-x))
                     (when (< idx (* seq cols))
                       (declare p :uint (/ idx cols))
                       (declare i :uint (% idx cols))
                       (declare word :uint (/ i 4))
                       (declare lane :uint (% i 4))
                       (declare sh :uint 1)
                       (for (l 0 lane) (set sh (* sh 256)))
                       (declare gb :uint (* p out))
                       (declare acc :float 0.0)
                       (for (o 0 out)
                         (declare wpk :uint (bitcast-u (aref WP (+ (* o ng) word))))
                         (declare b :uint (% (/ wpk sh) 256))
                         (declare sv :float (- (float (% (+ b 128) 256)) 128.0))
                         (set acc (+ acc (* sv (* (aref BETA o) (aref G (+ gb o)))))))
                       (store (aref X idx) acc)))))
      nelisp-gpu-kernels)

;; C = A + B, elementwise.  There is a hand-built `vadd' SPIR-V module in
;; nelisp-gpu-spirv.el, but a residual connection inside a fused block wants a
;; kernel whose buffer order and push constants are the same shape as every
;; other kernel here, rather than one whose ABI has to be looked up.
(push (cons 'add2
            '(:buffers (A B C) :push (n) :local-size 64
              :body ((declare i :uint (gid-x))
                     (when (< i n)
                       (store (aref C i) (+ (aref A i) (aref B i)))))))
      nelisp-gpu-kernels)

;; RMSNorm applied per attention head, which is Qwen3's QK-norm: q and k are
;; normalised within each head, with a shared HD-wide gain, BEFORE the rotation.
;; One thread per (position, head).  EPS is 1e-6, matching the only value the
;; callers use; it is not a push constant because push constants are uint32 and
;; a float one would have to be smuggled through a bitcast for no gain.
(push (cons 'rmsnorm-heads
            '(:buffers (X G Y) :push (seq nheads hd) :local-size 64
              :body ((declare idx :uint (gid-x))
                     (when (< idx (* seq nheads))
                       (declare base :uint (* idx hd))
                       (declare ss :float 0.0)
                       (for (i 0 hd)
                         (declare v :float (aref X (+ base i)))
                         (set ss (+ ss (* v v))))
                       (declare inv :float
                                (/ 1.0 (sqrt (+ (/ ss (float hd)) 0.000001))))
                       (for (j 0 hd)
                         (store (aref Y (+ base j))
                                (* (* (aref X (+ base j)) inv) (aref G j))))))))
      nelisp-gpu-kernels)

;; Half-split rotary embedding -- the GPT-NeoX convention Qwen3 and Llama use,
;; pairing element i with i + HD/2.  NOT `rope-apply', which pairs adjacent
;; elements; the two disagree substantially (an 8-wide head at position 3
;; differs by 5.8) and neither complains, because the vector is the right
;; length either way.  That mismatch is one of the four silent convention
;; errors this project has already paid for once.
;;
;; One thread per (position, head, pair).  Reads X and writes Y, so the two
;; must be different buffers: the rotation needs both halves of the original.
;; SGN is the sine's sign, as a float bit pattern: +1 rotates, -1 rotates back.
;; The inverse of (a0 c - a1 s, a1 c + a0 s) is (a0 c + a1 s, a1 c - a0 s), so
;; the backward is this kernel with the sine negated and nothing else -- which
;; is worth having as one kernel rather than two that could drift apart.
(push (cons 'rope-half
            '(:buffers (X Y) :push (seq nheads hd rbase sgn) :local-size 64
              :body ((declare idx :uint (gid-x))
                     (declare half :uint (/ hd 2))
                     (when (< idx (* (* seq nheads) half))
                       (declare m :uint (% idx half))
                       (declare tmp :uint (/ idx half))
                       (declare h :uint (% tmp nheads))
                       (declare p :uint (/ tmp nheads))
                       (declare b0 :uint (+ (* p (* nheads hd)) (* h hd)))
                       (declare ex :float (/ (* 2.0 (float m)) (float hd)))
                       ;; RBASE arrives as the float's bit pattern, not as an
                       ;; integer: push constants are uint32 and a rope base is
                       ;; a float in the config (1000000.0).  Truncating it
                       ;; would work for every base anyone uses and quietly
                       ;; stop working for one that is not integral.
                       (declare theta :float
                                (/ (float p) (pow (bitcast-f rbase) ex)))
                       (declare c :float (cos theta))
                       (declare s :float (* (bitcast-f sgn) (sin theta)))
                       (declare a0 :float (aref X (+ b0 m)))
                       (declare a1 :float (aref X (+ b0 (+ m half))))
                       (store (aref Y (+ b0 m)) (- (* a0 c) (* a1 s)))
                       (store (aref Y (+ b0 (+ m half)))
                              (+ (* a1 c) (* a0 s)))))))
      nelisp-gpu-kernels)

;; Quantize SEQ rows to int8 and pack four lanes per word, plus the per-row
;; scale -- the input side of `bitlinear-dp4a-rows' done on the device.
;;
;; This is what lets a tensor that is already on the GPU feed an int8 linear.
;; Without it an f32 intermediate has to come back to Elisp to be packed and go
;; up again, and that round trip is the thing worth avoiding: the boundary
;; costs about 3 microseconds a float out and 1.2 back, which is more than the
;; arithmetic of most of a block.
;;
;; One thread per row.  The rounding is `uint(|q| + 0.5)' with a clamp at 127,
;; matching `nl-llm-wgpu-pack-act' exactly rather than approximately -- these
;; two produce the same bytes or the GPU and CPU paths stop being comparable.
;; Lanes are assembled with multiplies because the DSL has no shifts, and the
;; word is bitcast into the float buffer on the way out.
(push (cons 'pack-act-rows
            '(:buffers (X XQ GAMMA) :push (seq cols ng) :local-size 64
              :body ((declare row :uint (gid-x))
                     (when (< row seq)
                       (declare base :uint (* row cols))
                       (declare amax :float 0.0)
                       (for (c 0 cols)
                         (declare v :float (aref X (+ base c)))
                         (declare av :float v)
                         (when (< v 0.0) (set av (- 0.0 v)))
                         (when (> av amax) (set amax av)))
                       (declare gamma :float (/ amax 127.0))
                       (store (aref GAMMA row) gamma)
                       (declare wb :uint (* row ng))
                       (for (w 0 ng)
                         (declare word :uint 0)
                         (declare sh :uint 1)
                         (for (l 0 4)
                           (declare c :uint (+ (* w 4) l))
                           (declare lane :uint 0)
                           (when (< c cols)
                             (declare v :float (aref X (+ base c)))
                             (declare q :float 0.0)
                             (when (> gamma 0.0) (set q (/ v gamma)))
                             (declare neg :uint 0)
                             (declare aq :float q)
                             (when (< q 0.0) (set neg 1) (set aq (- 0.0 q)))
                             (declare ri :uint (uint (+ aq 0.5)))
                             (when (> ri 127) (set ri 127))
                             (set lane ri)
                             (when (= neg 1) (set lane (% (- 256 ri) 256))))
                           (set word (+ word (* lane sh)))
                           (set sh (* sh 256)))
                         (store (aref XQ (+ wb w)) (bitcast-f word)))))))
      nelisp-gpu-kernels)

;; Causal grouped-query attention, one thread per (head, query position).
;; Q is SEQ x HEADS*HD, K and V are SEQ x KVHEADS*HD, CTX is SEQ x HEADS*HD,
;; all with RoPE and QK-norm already applied -- this is only the attention.
;;
;; Three passes over the keys rather than two, because a thread cannot hold a
;; row of scores: their length is SEQ, which is a push constant, and the DSL
;; has no runtime-sized private array.  So the score for (i,j) is recomputed
;; for the maximum, for the sum, and again while accumulating.  That is four
;; dot products of length HD per key instead of two, which is the right trade
;; on a GPU and the wrong one in Elisp -- where this loop costs 311s a step at
;; seq 48 precisely because it is quadratic and interpreted.
;;
;; The accumulation goes through CTX itself instead of a register array, for
;; the same reason.  Each thread owns one (i, head) slice of it, so there is
;; no sharing and no barrier.
(push (cons 'attn-causal-gqa
            '(:buffers (Q K V CTX) :push (seq heads kvheads hd) :local-size 64
              :body ((declare idx :uint (gid-x))
                     (when (< idx (* heads seq))
                       (declare h :uint (/ idx seq))
                       (declare i :uint (% idx seq))
                       (declare qdim :uint (* heads hd))
                       (declare kvdim :uint (* kvheads hd))
                       (declare grp :uint (/ heads kvheads))
                       (declare qb :uint (+ (* i qdim) (* h hd)))
                       (declare kc :uint (* (/ h grp) hd))
                       (declare scale :float (/ 1.0 (sqrt (float hd))))
                       (declare n :uint (+ i 1))
                       ;; pass 1: the maximum, so the exponential cannot overflow
                       (declare mx :float -1.0e30)
                       (for (j 0 n)
                         (declare kb :uint (+ (* j kvdim) kc))
                         (declare acc :float 0.0)
                         (for (t 0 hd)
                           (set acc (+ acc (* (aref Q (+ qb t)) (aref K (+ kb t))))))
                         (set acc (* acc scale))
                         (when (> acc mx) (set mx acc)))
                       ;; pass 2: the normaliser
                       (declare sm :float 0.0)
                       (for (j 0 n)
                         (declare kb :uint (+ (* j kvdim) kc))
                         (declare acc :float 0.0)
                         (for (t 0 hd)
                           (set acc (+ acc (* (aref Q (+ qb t)) (aref K (+ kb t))))))
                         (set sm (+ sm (exp (- (* acc scale) mx)))))
                       ;; pass 3: the context, accumulated in place
                       (for (t 0 hd) (store (aref CTX (+ qb t)) 0.0))
                       (for (j 0 n)
                         (declare kb :uint (+ (* j kvdim) kc))
                         (declare acc :float 0.0)
                         (for (t 0 hd)
                           (set acc (+ acc (* (aref Q (+ qb t)) (aref K (+ kb t))))))
                         (declare pj :float (/ (exp (- (* acc scale) mx)) sm))
                         (for (t 0 hd)
                           (store (aref CTX (+ qb t))
                                  (+ (aref CTX (+ qb t)) (* pj (aref V (+ kb t)))))))))))
      nelisp-gpu-kernels)

;; --- BitNet b1.58 Phase B: packed ternary-weight matmul ---------------------
;; Ternary weights are packed as base-4 codes (tern+1 in {0,1,2}), PK codes per
;; f32 (so the weight buffer is PK x smaller -- bandwidth/VRAM win on Pascal).
;; Y (seq x out) = X (seq x in, f32) . Wq^T + BIAS, Wq = BETA[0]*ternary, where the
;; weight row o is FCOUNT packed floats (FCOUNT = ceil(in/PK)); each packed float
;; is read ONCE and its PK codes peeled off with %4 // /4 (no bitcast needed).
(push (cons 'bitlinear-packed
            '(:buffers (X WPK BIAS BETA Y) :push (seq in out pk fcount) :local-size 64
              :body ((declare idx :uint (gid-x))
                     (when (< idx (* seq out))
                       (declare s :uint (/ idx out)) (declare o :uint (% idx out))
                       (declare acc :float (aref BIAS o)) (declare beta :float (aref BETA 0))
                       (declare xb :uint (* s in)) (declare rowf :uint (* o fcount))
                       (for (f 0 fcount)
                         (declare packed :uint (uint (aref WPK (+ rowf f))))
                         (declare i0 :uint (* f pk))
                         (for (z 0 pk)
                           (declare i :uint (+ i0 z))
                           (when (< i in)
                             (declare code :uint (% packed 4))
                             (declare tern :float (- (float code) 1.0))
                             (set acc (+ acc (* (aref X (+ xb i)) (* beta tern)))))
                           (set packed (/ packed 4))))
                       (store (aref Y idx) acc)))))
      nelisp-gpu-kernels)

;; Per-row-beta packed ternary linear: like bitlinear-packed but BETA is indexed
;; by the output row, so several projections with DIFFERENT absmean scales (e.g.
;; Q|K|V or gate|up) can be concatenated into ONE packed weight and run in ONE
;; dispatch (fused multi-projection -> fewer dispatches per token).
(push (cons 'bitlinear-packed-v
            '(:buffers (X WPK BIAS BETA Y) :push (seq in out pk fcount) :local-size 64
              :body ((declare idx :uint (gid-x))
                     (when (< idx (* seq out))
                       (declare s :uint (/ idx out)) (declare o :uint (% idx out))
                       (declare acc :float (aref BIAS o)) (declare beta :float (aref BETA o))
                       (declare xb :uint (* s in)) (declare rowf :uint (* o fcount))
                       (for (f 0 fcount)
                         (declare packed :uint (uint (aref WPK (+ rowf f))))
                         (declare i0 :uint (* f pk))
                         (for (z 0 pk)
                           (declare i :uint (+ i0 z))
                           (when (< i in)
                             (declare code :uint (% packed 4))
                             (declare tern :float (- (float code) 1.0))
                             (set acc (+ acc (* (aref X (+ xb i)) (* beta tern)))))
                           (set packed (/ packed 4))))
                       (store (aref Y idx) acc)))))
      nelisp-gpu-kernels)

;; Append one token's raw K/V (taken from a fused QKV buffer at offsets dim and
;; dim+kvdim) into the resident paged streaming pools CK/CV at physical base WBASE.
(push (cons 'qkv-append
            '(:buffers (QKV CK CV) :push (dim kvdim wbase) :local-size 64
              :body ((declare idx :uint (gid-x))
                     (when (< idx kvdim)
                       (store (aref CK (+ wbase idx)) (aref QKV (+ dim idx)))
                       (store (aref CV (+ wbase idx)) (aref QKV (+ dim (+ kvdim idx))))))))
      nelisp-gpu-kernels)

;; GPU streaming attention driven by a precomputed entry list ENT (ne pairs of
;; [physical-base, cache-relative-pos]): one thread per output dim attends every
;; kept sink+window entry, RoPE'ing K by its cache-relative pos and Q by QCREL in
;; the kernel (CO/SI = cos/sin tables indexed [crel*half + m], pairs (2m,2m+1) to
;; match nl-llm--rope-block).  Two-pass softmax, no per-thread arrays.  GQA aware.
(push (cons 'attn-stream-entries
            '(:buffers (Q CK CV ENT CO SI C) :push (dim heads kvheads ne qcrel) :local-size 64
              :body ((declare idx :uint (gid-x))
                     (declare hd :uint (/ dim heads)) (declare grp :uint (/ heads kvheads)) (declare half :uint (/ hd 2))
                     (when (< idx dim)
                       (declare h :uint (/ idx hd)) (declare t :uint (% idx hd)) (declare kvh :uint (/ h grp))
                       (declare c0q :uint (* h hd)) (declare coef :float (/ 1.0 (sqrt (float hd))))
                       (declare mx :float -1.0e30)
                       (for (r 0 ne)
                         (declare base :uint (uint (aref ENT (* 2 r)))) (declare crel :uint (uint (aref ENT (+ (* 2 r) 1))))
                         (declare kb :uint (+ base (* kvh hd))) (declare acc :float 0.0)
                         (for (m 0 half)
                           (declare ci :uint (+ (* crel half) m)) (declare cc :float (aref CO ci)) (declare ss :float (aref SI ci))
                           (declare k0 :float (aref CK (+ kb (* 2 m)))) (declare k1 :float (aref CK (+ kb (+ (* 2 m) 1))))
                           (declare kr0 :float (- (* k0 cc) (* k1 ss))) (declare kr1 :float (+ (* k0 ss) (* k1 cc)))
                           (declare qci :uint (+ (* qcrel half) m)) (declare qcc :float (aref CO qci)) (declare qss :float (aref SI qci))
                           (declare q0 :float (aref Q (+ c0q (* 2 m)))) (declare q1 :float (aref Q (+ c0q (+ (* 2 m) 1))))
                           (declare qr0 :float (- (* q0 qcc) (* q1 qss))) (declare qr1 :float (+ (* q0 qss) (* q1 qcc)))
                           (set acc (+ acc (+ (* qr0 kr0) (* qr1 kr1)))))
                         (declare s :float (* acc coef)) (when (> s mx) (set mx s)))
                       (declare z :float 0.0) (declare ctx :float 0.0)
                       (for (r 0 ne)
                         (declare base :uint (uint (aref ENT (* 2 r)))) (declare crel :uint (uint (aref ENT (+ (* 2 r) 1))))
                         (declare kb :uint (+ base (* kvh hd))) (declare acc :float 0.0)
                         (for (m 0 half)
                           (declare ci :uint (+ (* crel half) m)) (declare cc :float (aref CO ci)) (declare ss :float (aref SI ci))
                           (declare k0 :float (aref CK (+ kb (* 2 m)))) (declare k1 :float (aref CK (+ kb (+ (* 2 m) 1))))
                           (declare kr0 :float (- (* k0 cc) (* k1 ss))) (declare kr1 :float (+ (* k0 ss) (* k1 cc)))
                           (declare qci :uint (+ (* qcrel half) m)) (declare qcc :float (aref CO qci)) (declare qss :float (aref SI qci))
                           (declare q0 :float (aref Q (+ c0q (* 2 m)))) (declare q1 :float (aref Q (+ c0q (+ (* 2 m) 1))))
                           (declare qr0 :float (- (* q0 qcc) (* q1 qss))) (declare qr1 :float (+ (* q0 qss) (* q1 qcc)))
                           (set acc (+ acc (+ (* qr0 kr0) (* qr1 kr1)))))
                         (declare e :float (exp (- (* acc coef) mx))) (set z (+ z e))
                         (set ctx (+ ctx (* e (aref CV (+ base (+ (* kvh hd) t)))))))
                       (store (aref C idx) (/ ctx z))))))
      nelisp-gpu-kernels)

;; --- PagedAttention: block-paged KV cache (decode) --------------------------
;; KV lives in a shared POOL of fixed-size blocks; a per-sequence block TABLE
;; (B x mbps) maps logical block -> physical block id.  The physical slot for
;; sequence s position pos is block TABLE[s*mbps + pos/bs], offset pos%bs.
;; Append B rows SRC (B x kvdim) into the POOL through the TABLE at POS[0].
(push (cons 'cache-append-paged
            '(:buffers (SRC POS TABLE POOL) :push (B kvdim bs mbps) :local-size 64
              :body ((declare idx :uint (gid-x))
                     (when (< idx (* B kvdim))
                       (declare s :uint (/ idx kvdim)) (declare t :uint (% idx kvdim))
                       (declare pos :uint (uint (aref POS 0)))
                       (declare lb :uint (/ pos bs)) (declare off :uint (% pos bs))
                       (declare phys :uint (uint (aref TABLE (+ (* s mbps) lb))))
                       (store (aref POOL (+ (* (+ (* phys bs) off) kvdim) t)) (aref SRC idx))))))
      nelisp-gpu-kernels)
;; Per-sequence single-query attention over the paged POOL: C (B x dim).
;; Sequence s attends positions 0..POS[0], gathering K/V through the block TABLE.
(push (cons 'decode-attn-paged
            '(:buffers (Q CK CV POS TABLE C) :push (B dim heads kvheads bs mbps) :local-size 64
              :body ((declare idx :uint (gid-x))
                     (declare hd :uint (/ dim heads)) (declare grp :uint (/ heads kvheads)) (declare kvdim :uint (* kvheads hd))
                     (when (< idx (* B dim))
                       (declare s :uint (/ idx dim)) (declare c :uint (% idx dim))
                       (declare h :uint (/ c hd)) (declare t :uint (% c hd)) (declare kvh :uint (/ h grp))
                       (declare pos :uint (uint (aref POS 0))) (declare len :uint (+ pos 1))
                       (declare c0q :uint (+ (* s dim) (* h hd))) (declare coef :float (/ 1.0 (sqrt (float hd))))
                       (declare mx :float -1.0e30)
                       (for (j 0 len)
                         (declare lb :uint (/ j bs)) (declare off :uint (% j bs))
                         (declare phys :uint (uint (aref TABLE (+ (* s mbps) lb))))
                         (declare kb :uint (+ (* (+ (* phys bs) off) kvdim) (* kvh hd))) (declare acc :float 0.0)
                         (for (tt 0 hd) (set acc (+ acc (* (aref Q (+ c0q tt)) (aref CK (+ kb tt))))))
                         (declare sc :float (* acc coef)) (when (> sc mx) (set mx sc)))
                       (declare z :float 0.0) (declare ctx :float 0.0)
                       (for (j 0 len)
                         (declare lb :uint (/ j bs)) (declare off :uint (% j bs))
                         (declare phys :uint (uint (aref TABLE (+ (* s mbps) lb))))
                         (declare kb :uint (+ (* (+ (* phys bs) off) kvdim) (* kvh hd))) (declare acc :float 0.0)
                         (for (tt 0 hd) (set acc (+ acc (* (aref Q (+ c0q tt)) (aref CK (+ kb tt))))))
                         (declare e :float (exp (- (* acc coef) mx))) (set z (+ z e))
                         (set ctx (+ ctx (* e (aref CV (+ kb t))))))
                       (store (aref C idx) (/ ctx z))))))
      nelisp-gpu-kernels)

;; --- Tree-attention: batched draft-tree verify in one dispatch --------------
;; M draft-tree nodes each attend over a SHARED context cache CK/CV (LEN[0]
;; entries) plus their ancestor chain among the nodes (NK/NV, walked via the
;; parent array PAR, sentinel = M for a root).  Q/CK/NK are pre-RoPE'd; this is
;; pure masked attention -- the core of a one-forward tree verify.  GQA: kv head
;; = h/grp.  MAXDEPTH bounds the chain walk.
(push (cons 'tree-attn
            '(:buffers (Q CK CV NK NV PAR LEN C) :push (M dim heads kvheads maxdepth) :local-size 64
              :body ((declare idx :uint (gid-x))
                     (declare hd :uint (/ dim heads)) (declare grp :uint (/ heads kvheads)) (declare kvdim :uint (* kvheads hd))
                     (when (< idx (* M dim))
                       (declare i :uint (/ idx dim)) (declare c :uint (% idx dim))
                       (declare h :uint (/ c hd)) (declare t :uint (% c hd)) (declare kvh :uint (/ h grp))
                       (declare L :uint (uint (aref LEN 0)))
                       (declare c0q :uint (+ (* i dim) (* h hd))) (declare coef :float (/ 1.0 (sqrt (float hd))))
                       (declare mx :float -1.0e30)
                       (for (j 0 L)
                         (declare kb :uint (+ (* j kvdim) (* kvh hd))) (declare acc :float 0.0)
                         (for (tt 0 hd) (set acc (+ acc (* (aref Q (+ c0q tt)) (aref CK (+ kb tt))))))
                         (declare s :float (* acc coef)) (when (> s mx) (set mx s)))
                       (declare cur :uint i)
                       (for (d 0 maxdepth)
                         (when (< cur M)
                           (declare kb :uint (+ (* cur kvdim) (* kvh hd))) (declare acc :float 0.0)
                           (for (tt 0 hd) (set acc (+ acc (* (aref Q (+ c0q tt)) (aref NK (+ kb tt))))))
                           (declare s :float (* acc coef)) (when (> s mx) (set mx s))
                           (set cur (uint (aref PAR cur)))))
                       (declare z :float 0.0) (declare ctx :float 0.0)
                       (for (j 0 L)
                         (declare kb :uint (+ (* j kvdim) (* kvh hd))) (declare acc :float 0.0)
                         (for (tt 0 hd) (set acc (+ acc (* (aref Q (+ c0q tt)) (aref CK (+ kb tt))))))
                         (declare e :float (exp (- (* acc coef) mx))) (set z (+ z e))
                         (set ctx (+ ctx (* e (aref CV (+ kb t))))))
                       (declare cur2 :uint i)
                       (for (d 0 maxdepth)
                         (when (< cur2 M)
                           (declare kb :uint (+ (* cur2 kvdim) (* kvh hd))) (declare acc :float 0.0)
                           (for (tt 0 hd) (set acc (+ acc (* (aref Q (+ c0q tt)) (aref NK (+ kb tt))))))
                           (declare e :float (exp (- (* acc coef) mx))) (set z (+ z e))
                           (set ctx (+ ctx (* e (aref NV (+ kb t)))))
                           (set cur2 (uint (aref PAR cur2)))))
                       (store (aref C idx) (/ ctx z))))))
      nelisp-gpu-kernels)

;; Copy one block (bs*kvdim floats) from physical block SRC to DST within a paged
;; POOL, in place -- the GPU side of copy-on-write for a shared partial prefix block.
(push (cons 'block-copy
            '(:buffers (POOL) :push (bs kvdim src dst) :local-size 64
              :body ((declare i :uint (gid-x)) (declare bn :uint (* bs kvdim))
                     (when (< i bn)
                       (store (aref POOL (+ (* dst bn) i)) (aref POOL (+ (* src bn) i)))))))
      nelisp-gpu-kernels)

;; --- PagedAttention variable-length: per-sequence positions (LENS[s]) --------
;; Like the paged kernels but each sequence b decodes at its OWN length LENS[b]
;; (not a shared POS[0]), so a batch can hold sequences of different lengths and
;; share prefix blocks.  RoPE row b at LENS[b].
(push (cons 'decode-rope-b-v
            '(:buffers (X CO SI SG LENS C) :push (B cols heads) :local-size 64
              :body ((declare idx :uint (gid-x))
                     (declare hd :uint (/ cols heads)) (declare half :uint (/ hd 2)) (declare rh :uint (* heads half))
                     (when (< idx (* B rh))
                       (declare bb :uint (/ idx rh)) (declare rem :uint (% idx rh))
                       (declare m :uint (% rem half)) (declare h :uint (/ rem half))
                       (declare pos :uint (uint (aref LENS bb))) (declare ci :uint (+ (* pos half) m))
                       (declare cc :float (aref CO ci)) (declare ss :float (* (aref SI ci) (aref SG 0)))
                       (declare b0 :uint (+ (* bb cols) (* h hd))) (declare i0 :uint (+ b0 (* 2 m))) (declare i1 :uint (+ i0 1))
                       (declare a0 :float (aref X i0)) (declare a1 :float (aref X i1))
                       (store (aref C i0) (- (* a0 cc) (* a1 ss)))
                       (store (aref C i1) (+ (* a0 ss) (* a1 cc)))))))
      nelisp-gpu-kernels)
;; Append B rows SRC into the paged POOL, each at its sequence's length LENS[b].
(push (cons 'cache-append-paged-v
            '(:buffers (SRC LENS TABLE POOL) :push (B kvdim bs mbps) :local-size 64
              :body ((declare idx :uint (gid-x))
                     (when (< idx (* B kvdim))
                       (declare s :uint (/ idx kvdim)) (declare t :uint (% idx kvdim))
                       (declare pos :uint (uint (aref LENS s)))
                       (declare lb :uint (/ pos bs)) (declare off :uint (% pos bs))
                       (declare phys :uint (uint (aref TABLE (+ (* s mbps) lb))))
                       (store (aref POOL (+ (* (+ (* phys bs) off) kvdim) t)) (aref SRC idx))))))
      nelisp-gpu-kernels)
;; Per-sequence paged attention: sequence s attends 0..LENS[s] through its table.
(push (cons 'decode-attn-paged-v
            '(:buffers (Q CK CV LENS TABLE C) :push (B dim heads kvheads bs mbps) :local-size 64
              :body ((declare idx :uint (gid-x))
                     (declare hd :uint (/ dim heads)) (declare grp :uint (/ heads kvheads)) (declare kvdim :uint (* kvheads hd))
                     (when (< idx (* B dim))
                       (declare s :uint (/ idx dim)) (declare c :uint (% idx dim))
                       (declare h :uint (/ c hd)) (declare t :uint (% c hd)) (declare kvh :uint (/ h grp))
                       (declare pos :uint (uint (aref LENS s))) (declare len :uint (+ pos 1))
                       (declare c0q :uint (+ (* s dim) (* h hd))) (declare coef :float (/ 1.0 (sqrt (float hd))))
                       (declare mx :float -1.0e30)
                       (for (j 0 len)
                         (declare lb :uint (/ j bs)) (declare off :uint (% j bs))
                         (declare phys :uint (uint (aref TABLE (+ (* s mbps) lb))))
                         (declare kb :uint (+ (* (+ (* phys bs) off) kvdim) (* kvh hd))) (declare acc :float 0.0)
                         (for (tt 0 hd) (set acc (+ acc (* (aref Q (+ c0q tt)) (aref CK (+ kb tt))))))
                         (declare sc :float (* acc coef)) (when (> sc mx) (set mx sc)))
                       (declare z :float 0.0) (declare ctx :float 0.0)
                       (for (j 0 len)
                         (declare lb :uint (/ j bs)) (declare off :uint (% j bs))
                         (declare phys :uint (uint (aref TABLE (+ (* s mbps) lb))))
                         (declare kb :uint (+ (* (+ (* phys bs) off) kvdim) (* kvh hd))) (declare acc :float 0.0)
                         (for (tt 0 hd) (set acc (+ acc (* (aref Q (+ c0q tt)) (aref CK (+ kb tt))))))
                         (declare e :float (exp (- (* acc coef) mx))) (set z (+ z e))
                         (set ctx (+ ctx (* e (aref CV (+ kb t))))))
                       (store (aref C idx) (/ ctx z))))))
      nelisp-gpu-kernels)

;; --- modern-block training kernels (RMSNorm / RoPE / SwiGLU / CE) -----
;; Per-row inverse RMS: S[r] = 1/sqrt(mean(X[r]^2) + 1e-6).
(push (cons 'rmsnorm-istd
            '(:buffers (X S) :push (M N) :local-size 64
              :body ((declare r :uint (gid-x))
                     (when (< r M)
                       (declare base :uint (* r N)) (declare ss :float 0.0)
                       (for (k 0 N) (declare v :float (aref X (+ base k))) (set ss (+ ss (* v v))))
                       (store (aref S r) (/ 1.0 (sqrt (+ (/ ss (float N)) 0.000001))))))))
      nelisp-gpu-kernels)
;; RMSNorm forward: C[r,j] = X[r,j] * S[r] * G[j].
(push (cons 'rmsnorm-fwd
            '(:buffers (X S G C) :push (M N) :local-size 64
              :body ((declare idx :uint (gid-x))
                     (when (< idx (* M N))
                       (declare r :uint (/ idx N)) (declare j :uint (% idx N))
                       (store (aref C idx) (* (* (aref X idx) (aref S r)) (aref G j)))))))
      nelisp-gpu-kernels)
;; RMSNorm dx: per row, a=sum_k DY*G*X; DX[r,j]=S*DY*G - S^3*X*a/N.
(push (cons 'rmsnorm-dx
            '(:buffers (DY X S G DX) :push (M N) :local-size 64
              :body ((declare r :uint (gid-x))
                     (when (< r M)
                       (declare base :uint (* r N)) (declare is :float (aref S r)) (declare a :float 0.0)
                       (for (k 0 N) (set a (+ a (* (* (aref DY (+ base k)) (aref G k)) (aref X (+ base k))))))
                       (declare is3 :float (/ (* (* is is) is) (float N)))
                       (for (j 0 N)
                         (store (aref DX (+ base j))
                                (- (* (* is (aref DY (+ base j))) (aref G j))
                                   (* (* is3 (aref X (+ base j))) a))))))))
      nelisp-gpu-kernels)
;; RMSNorm dgamma: DG[j] = sum_r DY[r,j]*X[r,j]*S[r].
(push (cons 'rmsnorm-dgamma
            '(:buffers (DY X S DG) :push (M N) :local-size 64
              :body ((declare j :uint (gid-x))
                     (when (< j N)
                       (declare acc :float 0.0)
                       (for (r 0 M) (set acc (+ acc (* (* (aref DY (+ (* r N) j)) (aref X (+ (* r N) j))) (aref S r)))))
                       (store (aref DG j) acc)))))
      nelisp-gpu-kernels)
;; RoPE apply with host-precomputed cos/sin tables CO,SI (seq x half), sign SG[0]
;; (+1 forward, -1 backward = inverse rotation).  Rotates each (i0,i1) pair.
(push (cons 'rope-apply
            '(:buffers (X CO SI SG C) :push (seq dim heads) :local-size 64
              :body ((declare idx :uint (gid-x))
                     (declare hd :uint (/ dim heads)) (declare half :uint (/ hd 2))
                     (when (< idx (* (* seq heads) half))
                       (declare m :uint (% idx half)) (declare tmp :uint (/ idx half))
                       (declare h :uint (% tmp heads)) (declare p :uint (/ tmp heads))
                       (declare ci :uint (+ (* p half) m))
                       (declare cc :float (aref CO ci)) (declare ss :float (* (aref SI ci) (aref SG 0)))
                       (declare b0 :uint (+ (* p dim) (* h hd)))
                       (declare i0 :uint (+ b0 (* 2 m))) (declare i1 :uint (+ i0 1))
                       (declare a0 :float (aref X i0)) (declare a1 :float (aref X i1))
                       (store (aref C i0) (- (* a0 cc) (* a1 ss)))
                       (store (aref C i1) (+ (* a0 ss) (* a1 cc)))))))
      nelisp-gpu-kernels)
;; SiLU forward: C[i] = X[i] * sigmoid(X[i]).
(push (cons 'silu
            '(:buffers (X C) :push (n) :local-size 64
              :body ((declare i :uint (gid-x))
                     (when (< i n)
                       (declare x :float (aref X i)) (declare sg :float (/ 1.0 (+ 1.0 (exp (- 0.0 x)))))
                       (store (aref C i) (* x sg))))))
      nelisp-gpu-kernels)
;; SiLU backward: D[i] = G[i] * (sg*(1 + x*(1-sg))).
(push (cons 'silu-bwd
            '(:buffers (G X D) :push (n) :local-size 64
              :body ((declare i :uint (gid-x))
                     (when (< i n)
                       (declare x :float (aref X i)) (declare sg :float (/ 1.0 (+ 1.0 (exp (- 0.0 x)))))
                       (store (aref D i) (* (aref G i) (* sg (+ 1.0 (* x (- 1.0 sg))))))))))
      nelisp-gpu-kernels)
;; Elementwise product: C[i] = A[i] * B[i].
(push (cons 'mul
            '(:buffers (A B C) :push (n) :local-size 64
              :body ((declare i :uint (gid-x)) (when (< i n) (store (aref C i) (* (aref A i) (aref B i)))))))
      nelisp-gpu-kernels)
;; Row-softmax backward: DS[r,j] = P[r,j]*(G[r,j] - sum_k P[r,k]*G[r,k]).
(push (cons 'softmax-bwd
            '(:buffers (P G DS) :push (M N) :local-size 64
              :body ((declare r :uint (gid-x))
                     (when (< r M)
                       (declare base :uint (* r N)) (declare dot :float 0.0)
                       (for (k 0 N) (set dot (+ dot (* (aref P (+ base k)) (aref G (+ base k))))))
                       (for (j 0 N) (store (aref DS (+ base j)) (* (aref P (+ base j)) (- (aref G (+ base j)) dot))))))))
      nelisp-gpu-kernels)
;; In-place Adam: m,v resident (persist + update each step); H = [lr_t, b1, b2,
;; eps] resident (lr_t = lr*sqrt(1-b2^t)/(1-b1^t) refreshed per step on the host).
;;   m = b1*m + (1-b1)*g ; v = b2*v + (1-b2)*g^2 ; w -= lr_t * m/(sqrt(v)+eps).
(push (cons 'adam
            '(:buffers (W G M V H S) :push (n) :local-size 64
              :body ((declare i :uint (gid-x))
                     (when (< i n)
                       (declare g :float (* (aref S 0) (aref G i)))
                       (declare b1 :float (aref H 1)) (declare b2 :float (aref H 2))
                       (declare m :float (+ (* b1 (aref M i)) (* (- 1.0 b1) g)))
                       (declare v :float (+ (* b2 (aref V i)) (* (- 1.0 b2) (* g g))))
                       (store (aref M i) m) (store (aref V i) v)
                       (store (aref W i) (- (aref W i) (* (aref H 0) (/ m (+ (sqrt v) (aref H 3))))))))))
      nelisp-gpu-kernels)

;; --- MoE (top-k routing) kernels -------------------------------------
;; Top-K selection mask: MK[r,e] = 0 if logit LG[r,e] is among the row's K
;; largest, else -1e30 (added to the router logits before softmax).
(push (cons 'topk-mask
            '(:buffers (LG MK) :push (M E K) :local-size 64
              :body ((declare idx :uint (gid-x))
                     (when (< idx (* M E))
                       (declare r :uint (/ idx E)) (declare e :uint (% idx E))
                       (declare base :uint (* r E)) (declare ve :float (aref LG (+ base e)))
                       (declare cnt :uint 0)
                       (for (j 0 E) (when (> (aref LG (+ base j)) ve) (set cnt (+ cnt 1))))
                       (when (< cnt K) (store (aref MK idx) 0.0))
                       (when (< K (+ cnt 1)) (store (aref MK idx) -1.0e30))))))
      nelisp-gpu-kernels)
;; Scale rows: C[r,j] = Y[r,j] * S[r]  (per-row scalar gate).
(push (cons 'scale-rows
            '(:buffers (Y S C) :push (M N) :local-size 64
              :body ((declare idx :uint (gid-x))
                     (when (< idx (* M N))
                       (declare r :uint (/ idx N))
                       (store (aref C idx) (* (aref Y idx) (aref S r)))))))
      nelisp-gpu-kernels)
;; Row dot: D[r] = sum_j G[r,j] * Y[r,j]  (gradient of the per-row gate scalar).
(push (cons 'rowdot
            '(:buffers (G Y D) :push (M N) :local-size 64
              :body ((declare r :uint (gid-x))
                     (when (< r M)
                       (declare base :uint (* r N)) (declare acc :float 0.0)
                       (for (j 0 N) (set acc (+ acc (* (aref G (+ base j)) (aref Y (+ base j))))))
                       (store (aref D r) acc)))))
      nelisp-gpu-kernels)

;; --- gather embedding (token indices instead of one-hot) -------------
;; Forward gather: C[i,j] = WTE[TOK[i], j].  TOK is a (seq) float buffer of
;; token indices (exact for indices < 2^24).
(push (cons 'embed-gather
            '(:buffers (TOK WTE C) :push (seq dim) :local-size 64
              :body ((declare idx :uint (gid-x))
                     (when (< idx (* seq dim))
                       (declare i :uint (/ idx dim)) (declare j :uint (% idx dim))
                       (declare tk :uint (uint (aref TOK i)))
                       (store (aref C idx) (aref WTE (+ (* tk dim) j)))))))
      nelisp-gpu-kernels)
;; Backward scatter-add: DW[t,j] = sum_{i: TOK[i]=t} GX[i,j].  One thread per
;; (t,j); no atomics needed (each output element owned by one thread).
(push (cons 'embed-bwd
            '(:buffers (TOK GX DW) :push (seq dim vocab) :local-size 64
              :body ((declare idx :uint (gid-x))
                     (when (< idx (* vocab dim))
                       (declare tt :uint (/ idx dim)) (declare j :uint (% idx dim))
                       (declare acc :float 0.0)
                       (for (i 0 seq)
                         (when (= (uint (aref TOK i)) tt)
                           (set acc (+ acc (aref GX (+ (* i dim) j))))))
                       (store (aref DW idx) acc)))))
      nelisp-gpu-kernels)
;; CE gradient from a target-index buffer TG (M): G[r,j]=(softmax-[[j=tg]])/M.
(push (cons 'ce-grad-idx
            '(:buffers (LG TG G) :push (M V) :local-size 64
              :body ((declare r :uint (gid-x))
                     (when (< r M)
                       (declare base :uint (* r V)) (declare mx :float (aref LG base))
                       (for (j 0 V) (declare v :float (aref LG (+ base j))) (when (> v mx) (set mx v)))
                       (declare s :float 0.0)
                       (for (j2 0 V) (set s (+ s (exp (- (aref LG (+ base j2)) mx)))))
                       (declare tgt :uint (uint (aref TG r))) (declare invm :float (/ 1.0 (float M)))
                       (for (j3 0 V)
                         (declare sub :float 0.0)
                         (when (= j3 tgt) (set sub 1.0))
                         (store (aref G (+ base j3))
                                (* (- (/ (exp (- (aref LG (+ base j3)) mx)) s) sub) invm)))))))
      nelisp-gpu-kernels)

;; Softmax cross-entropy gradient: G[r,j] = (softmax(LG)[r,j] - OH[r,j]) / M
;; where OH is the one-hot target matrix (M x V).
(push (cons 'ce-grad
            '(:buffers (LG OH G) :push (M V) :local-size 64
              :body ((declare r :uint (gid-x))
                     (when (< r M)
                       (declare base :uint (* r V)) (declare mx :float (aref LG base))
                       (for (j 0 V) (declare v :float (aref LG (+ base j))) (when (> v mx) (set mx v)))
                       (declare s :float 0.0)
                       (for (j2 0 V) (set s (+ s (exp (- (aref LG (+ base j2)) mx)))))
                       (declare invm :float (/ 1.0 (float M)))
                       (for (j3 0 V)
                         (store (aref G (+ base j3))
                                (* (- (/ (exp (- (aref LG (+ base j3)) mx)) s) (aref OH (+ base j3))) invm)))))))
      nelisp-gpu-kernels)
