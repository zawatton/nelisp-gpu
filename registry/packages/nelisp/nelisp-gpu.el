;;; nelisp-gpu.el --- Nelix recipe made by tools/make-recipe -*- lexical-binding: t; -*-

(require 'nelix-registry)

(nelix-package
 :name "nelisp-gpu"
 :version "0.3.1"
 :class 'emacs-package
 :systems
 '((x86_64-linux :source (:type url :url "file://dist/nelisp-gpu-0.3.1.tar.gz" :sha256 "sha256-343706e3185d3b8ed494d503aeaf07eb27b696f8d705855713f9cc601d13e3be") :dependencies nil :install (:type build :build-system emacs-package :pname "nelisp-gpu" :load-paths ("lisp") :extra-data-paths ("LICENSE" "host/vkserver.c" "host/vkquery.c" "host/vkfeatures.h" "host/vkdraw.h" "README.org") :features (nelisp-gpu-server)))))

;;; nelisp-gpu.el ends here
