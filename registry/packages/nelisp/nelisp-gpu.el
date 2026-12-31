;;; nelisp-gpu.el --- Nelix recipe made by tools/make-recipe -*- lexical-binding: t; -*-

(require 'nelix-registry)

(nelix-package
 :name "nelisp-gpu"
 :version "0.4.0"
 :class 'emacs-package
 :systems
 '((x86_64-linux :source (:type url :url "file://dist/nelisp-gpu-0.4.0.tar.gz" :sha256 "sha256-441f734675470a9b79fabc7a3871f3debec581f0110737a3569b496492d93e9d") :dependencies nil :install (:type build :build-system emacs-package :pname "nelisp-gpu" :load-paths ("lisp") :extra-data-paths ("LICENSE" "host/vkserver.c" "host/vkquery.c" "host/vkfeatures.h" "host/vkdraw.h" "README.org") :features (nelisp-gpu-server)))))

;;; nelisp-gpu.el ends here
