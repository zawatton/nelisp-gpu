;;; nelisp-gpu.el --- Nelix recipe made by tools/make-recipe -*- lexical-binding: t; -*-

(require 'nelix-registry)

(nelix-package
 :name "nelisp-gpu"
 :version "0.4.2"
 :class 'emacs-package
 :systems
 '((x86_64-linux :source (:type url :url "file://dist/nelisp-gpu-0.4.2.tar.gz" :sha256 "sha256-28ef919dccf253fe60823c2aae707b6190480d66137ec03a9cba137f03e9adf5") :dependencies nil :install (:type build :build-system emacs-package :pname "nelisp-gpu" :load-paths ("lisp") :extra-data-paths ("LICENSE" "host/vkserver.c" "host/vkquery.c" "host/vkfeatures.h" "host/vkdraw.h" "README.org") :features (nelisp-gpu-server)))))

;;; nelisp-gpu.el ends here
