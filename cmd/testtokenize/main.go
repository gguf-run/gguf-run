package main

import (
	"fmt"
	"os"
	"unsafe"

	"github.com/ebitengine/purego"
)

type ffiType struct {
	Size      uint64
	Alignment uint16
	Typ       uint16
	Elements  unsafe.Pointer
}

type ffiCif struct {
	Abi      uint32
	NArgs    uint32
	ArgTypes unsafe.Pointer
	RType    unsafe.Pointer
	Bytes    uint32
	Flags    uint32
}

type CModelParams struct {
	Devices               uintptr
	TensorBuftOverrides   uintptr
	NGpuLayers            int32
	SplitMode             int32
	MainGpu               int32
	TensorSplit           uintptr
	ProgressCallback      uintptr
	ProgressCallbackUserData uintptr
	KVOverrides           uintptr
	VocabOnly             uint8
	UseMmap               uint8
	UseDirectIo           uint8
	UseMlock              uint8
	CheckTensors          uint8
	UseExtraBufts         uint8
	NoHost                uint8
	NoAlloc               uint8
}

func loadLibffi() (ffiPrepCif, ffiCall uintptr, ffiTypes map[string]*ffiType, err error) {
	ffilib, e := purego.Dlopen("libffi.so.8", purego.RTLD_LAZY|purego.RTLD_GLOBAL)
	if e != nil {
		return 0, 0, nil, fmt.Errorf("libffi.so.8: %w", e)
	}

	prepCif, e := purego.Dlsym(ffilib, "ffi_prep_cif")
	if e != nil {
		return 0, 0, nil, e
	}

	call, e := purego.Dlsym(ffilib, "ffi_call")
	if e != nil {
		return 0, 0, nil, e
	}

	types := map[string]*ffiType{}
	typeNames := []string{"ffi_type_void", "ffi_type_pointer", "ffi_type_uint8", "ffi_type_sint32"}
	for _, n := range typeNames {
		addr, e := purego.Dlsym(ffilib, n)
		if e != nil {
			return 0, 0, nil, fmt.Errorf("%s: %w", n, e)
		}
		types[n] = *(**ffiType)(unsafe.Pointer(&addr))
	}
	return prepCif, call, types, nil
}

func main() {
	lib, err := purego.Dlopen(os.Args[1], purego.RTLD_LAZY|purego.RTLD_GLOBAL)
	if err != nil {
		panic(err)
	}

	var llamaBackendInit func()
	purego.RegisterLibFunc(&llamaBackendInit, lib, "llama_backend_init")
	if llamaBackendInit != nil {
		llamaBackendInit()
	}

	llamaTokenizeAddr, err := purego.Dlsym(lib, "llama_tokenize")
	if err != nil {
		panic(err)
	}

	llamaModelLoadFromFileAddr, err := purego.Dlsym(lib, "llama_model_load_from_file")
	if err != nil {
		panic(err)
	}

	ffiPrepCif, ffiCall, ffiTypes, err := loadLibffi()
	if err != nil {
		panic(err)
	}

	ffiPointerPtr := ffiTypes["ffi_type_pointer"]
	ffiUint8Ptr := ffiTypes["ffi_type_uint8"]
	ffiSint32Ptr := ffiTypes["ffi_type_sint32"]

	elems := []*ffiType{
		ffiPointerPtr, ffiPointerPtr,
		ffiSint32Ptr, ffiSint32Ptr, ffiSint32Ptr,
		ffiPointerPtr, ffiPointerPtr, ffiPointerPtr, ffiPointerPtr,
		ffiUint8Ptr, ffiUint8Ptr, ffiUint8Ptr, ffiUint8Ptr,
		ffiUint8Ptr, ffiUint8Ptr, ffiUint8Ptr, ffiUint8Ptr,
		nil,
	}

	modelParamsType := ffiType{
		Typ:      6,
		Elements: unsafe.Pointer(&elems[0]),
	}

	params := CModelParams{
		NGpuLayers: -1,
		MainGpu:   -1,
		UseMmap:   1,
	}

	var cif ffiCif
	atypes := [2]*ffiType{ffiPointerPtr, &modelParamsType}
	purego.SyscallN(ffiPrepCif,
		uintptr(unsafe.Pointer(&cif)),
		uintptr(2),
		uintptr(2),
		uintptr(unsafe.Pointer(ffiPointerPtr)),
		uintptr(unsafe.Pointer(&atypes[0])),
	)

	path := append([]byte(os.Args[2]), 0)
	var model uintptr
	pathPtr := unsafe.Pointer(&path[0])
	values := [2]unsafe.Pointer{
		unsafe.Pointer(&pathPtr),
		unsafe.Pointer(&params),
	}
	purego.SyscallN(ffiCall,
		uintptr(unsafe.Pointer(&cif)),
		llamaModelLoadFromFileAddr,
		uintptr(unsafe.Pointer(&model)),
		uintptr(unsafe.Pointer(&values[0])),
	)

	fmt.Fprintf(os.Stderr, "model at 0x%x\n", model)
	if model == 0 {
		panic("failed to load model")
	}

	// Also load the backends from libggml.so
	ggmlLib, err := purego.Dlopen("libggml.so.0", purego.RTLD_LAZY|purego.RTLD_GLOBAL)
	if err == nil {
		var ggmlBackendLoadAllFromPath func(path *byte)
		purego.RegisterLibFunc(&ggmlBackendLoadAllFromPath, ggmlLib, "ggml_backend_load_all_from_path")
		if ggmlBackendLoadAllFromPath != nil {
			libPath := append([]byte(os.Args[3]), 0)
			ggmlBackendLoadAllFromPath(&libPath[0])
		}
	}

	text := append([]byte("Hello"), 0)
	tokens := make([]int32, 100)

	fmt.Fprintf(os.Stderr, "before tokenize: addr=0x%x model=0x%x text=%p textLen=%d tokens=%p maxTokens=%d\n",
		llamaTokenizeAddr, model, &text[0], int32(5), &tokens[0], int32(100))

	n, _, _ := purego.SyscallN(llamaTokenizeAddr,
		model,
		uintptr(unsafe.Pointer(&text[0])),
		uintptr(int32(5)),
		uintptr(unsafe.Pointer(&tokens[0])),
		uintptr(int32(100)),
		uintptr(int32(1)),
		uintptr(int32(0)),
	)
	fmt.Fprintf(os.Stderr, "tokenize returned %d\n", int32(n))
	if int32(n) < 0 {
		panic("tokenize failed")
	}
	fmt.Printf("tokens: %v\n", tokens[:n])
}
