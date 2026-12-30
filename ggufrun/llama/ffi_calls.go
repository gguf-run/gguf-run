package llama

import (
	"encoding/binary"
	"fmt"
	"runtime"
	"sync"
	"unsafe"

	"github.com/ebitengine/purego"
)

// ffiType mirrors the C ffi_type struct from libffi.
type ffiType struct {
	Size      uint64
	Alignment uint16
	Typ       uint16
	Elements  unsafe.Pointer // **ffi_type, nil-terminated array for struct types
}

// ffiCif mirrors the first 6 fields of the C ffi_cif struct.
type ffiCif struct {
	Abi      uint32
	NArgs    uint32
	ArgTypes unsafe.Pointer // **ffi_type
	RType    unsafe.Pointer // *ffi_type
	Bytes    uint32
	Flags    uint32
}

// llama_model_params and llama_context_params are deliberately NOT mirrored
// as Go structs: their layouts drift between llama.cpp releases (e.g. the
// load_mode/lazy_mode fields and removal of the use_mmap bools in newer
// releases; n_outputs_max_per_seq and later fields in context params).
// Instead we obtain correctly-sized, correctly-initialized instances from
// the library's own llama_model_default_params /
// llama_context_default_params and pass those opaque byte buffers by value
// through libffi, patching only fields whose offsets are stable across
// releases (see LoadModelFFI / InitFromModelFFI).
//
// Byte offsets patched (verified against upstream llama.h across b9564..1.1.x
// and by probing the installed library's default-params output):
//   - model_params.n_gpu_layers: offset 16 (int32; preceded only by the two
//     pointer fields devices/tensor_buft_overrides in every release)
//   - context_params.n_ctx/n_batch/n_ubatch: offsets 0/4/8 (int32/uint32;
//     the first three fields in every release)
const (
	modelParamsOpaqueBytes   = 256 // >= sizeof(llama_model_params): 72 (b9564) .. 80 (1.1.x)
	contextParamsOpaqueBytes = 512 // >= sizeof(llama_context_params): 160 (b9672) .. 176+ (1.1.x)
	offModelParamsNGpuLayers = 16
	offContextParamsNCtx     = 0
	offContextParamsNBatch   = 4
	offContextParamsNUBatch  = 8
)

const (
	ffiTypeVoid = iota
	ffiTypeInt
	ffiTypeFloat
	ffiTypeDouble
	ffiTypeLongdouble
	ffiTypeUint8
	ffiTypeSint8
	ffiTypeUint16
	ffiTypeSint16
	ffiTypeUint32
	ffiTypeSint32
	ffiTypeUint64
	ffiTypeSint64
	ffiTypeStruct
	ffiTypePointer
	ffiTypeComplex
)

// Predefined ffi_type pointers loaded from libffi.
var (
	ffiTypeVoidPtr    *ffiType
	ffiTypeU8Ptr      *ffiType
	ffiTypeS32Ptr     *ffiType
	ffiTypeU32Ptr     *ffiType
	ffiTypeFloatPtr   *ffiType
	ffiTypePointerPtr *ffiType
	ffiTypeU64Ptr     *ffiType
)

// Composite ffi_type values for llama C structs.
var (
	cModelParamsType   ffiType
	cContextParamsType ffiType
	cBatchType         ffiType
	initTypesOnce      sync.Once
)

// Stable backing arrays for composite type element lists (keep GC from
// collecting them since ffi_type.Elements points into slice backing store).
var (
	modelParamElems   []*ffiType
	contextParamElems []*ffiType
	batchElems        []*ffiType
)

// makeOpaqueElems builds a nil-terminated ffi_type element list of n uint64
// entries: a fully-covering, gap-free struct description, so libffi copies
// the buffer byte-for-byte regardless of the library's actual struct layout.
func makeOpaqueElems(n int) []*ffiType {
	elems := make([]*ffiType, n+1)
	for i := range elems {
		elems[i] = ffiTypeU64Ptr
	}
	elems[n] = nil
	return elems
}

func initTypes() {
	initTypesOnce.Do(func() {
		modelParamElems = makeOpaqueElems(modelParamsOpaqueBytes / 8)
		cModelParamsType = ffiType{
			Size:      modelParamsOpaqueBytes,
			Alignment: 8,
			Typ:       ffiTypeStruct,
			Elements:  unsafe.Pointer(&modelParamElems[0]),
		}

		contextParamElems = makeOpaqueElems(contextParamsOpaqueBytes / 8)
		cContextParamsType = ffiType{
			Size:      contextParamsOpaqueBytes,
			Alignment: 8,
			Typ:       ffiTypeStruct,
			Elements:  unsafe.Pointer(&contextParamElems[0]),
		}

		batchElems = []*ffiType{
			ffiTypeS32Ptr,
			ffiTypePointerPtr,
			ffiTypePointerPtr,
			ffiTypePointerPtr,
			ffiTypePointerPtr,
			ffiTypePointerPtr,
			ffiTypePointerPtr,
			nil,
		}
		cBatchType = ffiType{
			Size:      56,
			Alignment: 8,
			Typ:       ffiTypeStruct,
			Elements:  unsafe.Pointer(&batchElems[0]),
		}
	})
}

// Libffi function addresses loaded at runtime.
var (
	prepCifFn uintptr
	callFn    uintptr
)

// ffiABI returns the FFI_DEFAULT_ABI value for the current platform.
func ffiABI() uint32 {
	switch runtime.GOARCH {
	case "arm64":
		return 1
	default:
		return 2
	}
}

// loadLibffi errors
var (
	libffiLoadOnce sync.Once
	libffiLoadErr  error
)

func loadLibffi() error {
	libffiLoadOnce.Do(func() {
		handle, err := purego.Dlopen("libffi.so.8", purego.RTLD_LAZY|purego.RTLD_GLOBAL)
		if err != nil {
			libffiLoadErr = fmt.Errorf("libffi.so.8 not found: %w\nInstall with: apt install libffi8  (Debian/Ubuntu)\n          or: apk add libffi       (Alpine)\n          or: pacman -S libffi     (Arch)", err)
			return
		}

		prepCifFn, err = purego.Dlsym(handle, "ffi_prep_cif")
		if err != nil {
			libffiLoadErr = fmt.Errorf("ffi_prep_cif symbol not found: %w", err)
			return
		}

		callFn, err = purego.Dlsym(handle, "ffi_call")
		if err != nil {
			libffiLoadErr = fmt.Errorf("ffi_call symbol not found: %w", err)
			return
		}

		typePtrs := []struct {
			name string
			dst  **ffiType
		}{
			{"ffi_type_void", &ffiTypeVoidPtr},
			{"ffi_type_uint8", &ffiTypeU8Ptr},
			{"ffi_type_sint32", &ffiTypeS32Ptr},
			{"ffi_type_uint32", &ffiTypeU32Ptr},
			{"ffi_type_float", &ffiTypeFloatPtr},
			{"ffi_type_pointer", &ffiTypePointerPtr},
			{"ffi_type_uint64", &ffiTypeU64Ptr},
		}
		for _, tp := range typePtrs {
			addr, err := purego.Dlsym(handle, tp.name)
			if err != nil {
				libffiLoadErr = fmt.Errorf("%s symbol not found: %w", tp.name, err)
				return
			}
			*tp.dst = *(**ffiType)(unsafe.Pointer(&addr))
		}

		initTypes()
	})
	return libffiLoadErr
}

// callDefaultParams invokes a llama_*_default_params function (no arguments,
// struct returned by value) via libffi into an opaque, oversized buffer.
// The library's own defaults guarantee a correctly laid-out instance for
// whatever version is loaded.
func callDefaultParams(addr uintptr, typ *ffiType, words int) ([]uint64, error) {
	var cif ffiCif
	ret, _, _ := purego.SyscallN(prepCifFn,
		uintptr(unsafe.Pointer(&cif)),
		uintptr(ffiABI()),
		0,
		uintptr(unsafe.Pointer(typ)),
		0,
	)
	if ret != 0 {
		return nil, fmt.Errorf("ffi_prep_cif (default params) failed with status %d", ret)
	}
	buf := make([]uint64, words)
	purego.SyscallN(callFn,
		uintptr(unsafe.Pointer(&cif)),
		addr,
		uintptr(unsafe.Pointer(&buf[0])),
		0,
	)
	return buf, nil
}

// LoadModelFFI calls llama_model_load_from_file with correct struct-by-value ABI.
// Params come from llama_model_default_params with n_gpu_layers patched to -1
// (all layers offloaded); remaining defaults (load mode/mmap, extra bufts,
// split mode) are the library's own.
func LoadModelFFI(path *byte) (uintptr, error) {
	if LlamaModelLoadFromFileAddr == 0 {
		return 0, fmt.Errorf("llama_model_load_from_file not available")
	}
	if LlamaModelDefaultParamsAddr == 0 {
		return 0, fmt.Errorf("llama_model_default_params not available in this library version")
	}
	if err := loadLibffi(); err != nil {
		return 0, fmt.Errorf("libffi: %w", err)
	}

	params, err := callDefaultParams(LlamaModelDefaultParamsAddr, &cModelParamsType, modelParamsOpaqueBytes/8)
	if err != nil {
		return 0, err
	}
	b := unsafe.Slice((*byte)(unsafe.Pointer(&params[0])), modelParamsOpaqueBytes)
	binary.LittleEndian.PutUint32(b[offModelParamsNGpuLayers:], 0xFFFFFFFF) // n_gpu_layers = -1

	var cif ffiCif
	atypes := [2]*ffiType{ffiTypePointerPtr, &cModelParamsType}
	ret, _, _ := purego.SyscallN(prepCifFn,
		uintptr(unsafe.Pointer(&cif)),
		uintptr(ffiABI()),
		2,
		uintptr(unsafe.Pointer(ffiTypePointerPtr)),
		uintptr(unsafe.Pointer(&atypes[0])),
	)
	if ret != 0 {
		return 0, fmt.Errorf("ffi_prep_cif failed with status %d", ret)
	}

	var result uintptr
	pathPtr := unsafe.Pointer(path)
	values := [2]unsafe.Pointer{
		unsafe.Pointer(&pathPtr),
		unsafe.Pointer(&params[0]),
	}
	purego.SyscallN(callFn,
		uintptr(unsafe.Pointer(&cif)),
		LlamaModelLoadFromFileAddr,
		uintptr(unsafe.Pointer(&result)),
		uintptr(unsafe.Pointer(&values[0])),
	)
	if result == 0 {
		return 0, fmt.Errorf("llama_model_load_from_file returned NULL")
	}
	return result, nil
}

// InitFromModelFFI calls llama_init_from_model with correct struct-by-value ABI.
// Params come from llama_context_default_params with n_ctx/n_batch/n_ubatch
// patched; the remaining defaults (threads, rope scaling, cache types) are
// the library's own.
func InitFromModelFFI(model uintptr, ctxSize uint32) (uintptr, error) {
	if LlamaInitFromModelAddr == 0 {
		return 0, fmt.Errorf("llama_init_from_model not available")
	}
	if LlamaContextDefaultParamsAddr == 0 {
		return 0, fmt.Errorf("llama_context_default_params not available in this library version")
	}
	if err := loadLibffi(); err != nil {
		return 0, fmt.Errorf("libffi: %w", err)
	}

	params, err := callDefaultParams(LlamaContextDefaultParamsAddr, &cContextParamsType, contextParamsOpaqueBytes/8)
	if err != nil {
		return 0, err
	}
	b := unsafe.Slice((*byte)(unsafe.Pointer(&params[0])), contextParamsOpaqueBytes)
	binary.LittleEndian.PutUint32(b[offContextParamsNCtx:], ctxSize)
	binary.LittleEndian.PutUint32(b[offContextParamsNBatch:], 512)
	binary.LittleEndian.PutUint32(b[offContextParamsNUBatch:], 512)

	var cif ffiCif
	atypes := [2]*ffiType{ffiTypePointerPtr, &cContextParamsType}
	ret, _, _ := purego.SyscallN(prepCifFn,
		uintptr(unsafe.Pointer(&cif)),
		uintptr(ffiABI()),
		2,
		uintptr(unsafe.Pointer(ffiTypePointerPtr)),
		uintptr(unsafe.Pointer(&atypes[0])),
	)
	if ret != 0 {
		return 0, fmt.Errorf("ffi_prep_cif failed with status %d", ret)
	}

	var result uintptr
	modelPtr := model
	values := [2]unsafe.Pointer{
		unsafe.Pointer(&modelPtr),
		unsafe.Pointer(&params[0]),
	}
	purego.SyscallN(callFn,
		uintptr(unsafe.Pointer(&cif)),
		LlamaInitFromModelAddr,
		uintptr(unsafe.Pointer(&result)),
		uintptr(unsafe.Pointer(&values[0])),
	)
	if result == 0 {
		return 0, fmt.Errorf("llama_init_from_model returned NULL")
	}
	return result, nil
}

// DecodeFFI calls llama_decode with batch passed by value via FFI.
func DecodeFFI(ctx uintptr, batch *CBatch) (int32, error) {
	if LlamaDecodeAddr == 0 {
		return -1, fmt.Errorf("llama_decode not available")
	}
	if err := loadLibffi(); err != nil {
		return -1, fmt.Errorf("libffi: %w", err)
	}

	var cif ffiCif
	atypes := [2]*ffiType{ffiTypePointerPtr, &cBatchType}
	ret, _, _ := purego.SyscallN(prepCifFn,
		uintptr(unsafe.Pointer(&cif)),
		uintptr(ffiABI()),
		2,
		uintptr(unsafe.Pointer(ffiTypeS32Ptr)),
		uintptr(unsafe.Pointer(&atypes[0])),
	)
	if ret != 0 {
		return -1, fmt.Errorf("ffi_prep_cif failed with status %d", ret)
	}

	var result int32
	ctxPtr := ctx
	values := [2]unsafe.Pointer{
		unsafe.Pointer(&ctxPtr),
		unsafe.Pointer(batch),
	}
	purego.SyscallN(callFn,
		uintptr(unsafe.Pointer(&cif)),
		LlamaDecodeAddr,
		uintptr(unsafe.Pointer(&result)),
		uintptr(unsafe.Pointer(&values[0])),
	)
	if result != 0 {
		return result, fmt.Errorf("llama_decode failed with code %d", result)
	}
	return 0, nil
}
