ifeq ($(shell uname), Darwin)

libpixelforge.dylib: ops.h pixelforge.cpp metal_backend.mm
	clang++ -O2 -std=c++17 -fobjc-arc -shared -DPF_METAL '-DPF_SRC_DIR="$(CURDIR)"' \
		pixelforge.cpp metal_backend.mm -framework Metal -framework Foundation \
		-o libpixelforge.dylib

else ifneq ($(shell command -v nvcc),)

libpixelforge.so: ops.h pixelforge.cpp cuda_backend.cu
	nvcc -O2 -std=c++17 -shared -Xcompiler -fPIC -arch=native --fmad=false -DPF_CUDA \
		pixelforge.cpp cuda_backend.cu -o libpixelforge.so

else

libpixelforge.so: ops.h pixelforge.cpp
	g++ -O2 -std=c++17 -shared -fPIC pixelforge.cpp -o libpixelforge.so

endif

clean:
	rm -f libpixelforge.so libpixelforge.dylib
