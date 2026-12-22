#pragma once
// smrast_spirv_defs.h — Zero-dependency Khronos SPIR-V Unified1 binary constants.
// Every value is verified 1:1 against /usr/include/spirv/unified1/spirv.h so pure-IR
// passes and GPU-free unit tests require zero external Vulkan/SPIRV-Headers paths.

#include <cstdint>

namespace sm_spv {

inline constexpr uint32_t kMagicNumber = 0x07230203u;
inline constexpr uint32_t kVersion1_3  = 0x00010300u;

constexpr uint32_t make_op(uint32_t word_count, uint32_t opcode) noexcept {
    return (word_count << 16) | (opcode & 0xFFFFu);
}

// =============================================================================
// Opcodes (SpvOp*)
// =============================================================================
inline constexpr uint32_t OpNop                                  = 0u;
inline constexpr uint32_t OpUndef                                = 1u;
inline constexpr uint32_t OpSourceContinued                      = 2u;
inline constexpr uint32_t OpSource                               = 3u;
inline constexpr uint32_t OpSourceExtension                      = 4u;
inline constexpr uint32_t OpName                                 = 5u;
inline constexpr uint32_t OpMemberName                           = 6u;
inline constexpr uint32_t OpString                               = 7u;
inline constexpr uint32_t OpLine                                 = 8u;
inline constexpr uint32_t OpExtension                            = 10u;
inline constexpr uint32_t OpExtInstImport                        = 11u;
inline constexpr uint32_t OpExtInst                              = 12u;
inline constexpr uint32_t OpMemoryModel                          = 14u;
inline constexpr uint32_t OpEntryPoint                           = 15u;
inline constexpr uint32_t OpExecutionMode                        = 16u;
inline constexpr uint32_t OpCapability                           = 17u;

inline constexpr uint32_t OpTypeVoid                             = 19u;
inline constexpr uint32_t OpTypeBool                             = 20u;
inline constexpr uint32_t OpTypeInt                              = 21u;
inline constexpr uint32_t OpTypeFloat                            = 22u;
inline constexpr uint32_t OpTypeVector                           = 23u;
inline constexpr uint32_t OpTypeImage                            = 25u;
inline constexpr uint32_t OpTypeSampledImage                     = 27u;
inline constexpr uint32_t OpTypeArray                            = 28u;
inline constexpr uint32_t OpTypeRuntimeArray                     = 29u;
inline constexpr uint32_t OpTypeStruct                           = 30u;
inline constexpr uint32_t OpTypePointer                          = 32u;
inline constexpr uint32_t OpTypeFunction                         = 33u;
inline constexpr uint32_t OpTypeForwardPointer                   = 39u;

inline constexpr uint32_t OpConstantTrue                         = 41u;
inline constexpr uint32_t OpConstantFalse                        = 42u;
inline constexpr uint32_t OpConstant                             = 43u;
inline constexpr uint32_t OpConstantComposite                    = 44u;
inline constexpr uint32_t OpConstantSampler                      = 45u;
inline constexpr uint32_t OpConstantNull                         = 46u;
inline constexpr uint32_t OpSpecConstantTrue                     = 48u;
inline constexpr uint32_t OpSpecConstantFalse                    = 49u;
inline constexpr uint32_t OpSpecConstant                         = 50u;
inline constexpr uint32_t OpSpecConstantComposite                = 51u;
inline constexpr uint32_t OpSpecConstantOp                       = 52u;

inline constexpr uint32_t OpFunction                             = 54u;
inline constexpr uint32_t OpFunctionParameter                    = 55u;
inline constexpr uint32_t OpFunctionEnd                          = 56u;
inline constexpr uint32_t OpFunctionCall                         = 57u;
inline constexpr uint32_t OpVariable                             = 59u;
inline constexpr uint32_t OpImageTexelPointer                    = 60u;
inline constexpr uint32_t OpLoad                                 = 61u;
inline constexpr uint32_t OpStore                                = 62u;
inline constexpr uint32_t OpCopyMemory                           = 63u;
inline constexpr uint32_t OpCopyMemorySized                      = 64u;
inline constexpr uint32_t OpAccessChain                          = 65u;
inline constexpr uint32_t OpInBoundsAccessChain                  = 66u;
inline constexpr uint32_t OpPtrAccessChain                       = 67u;
inline constexpr uint32_t OpArrayLength                          = 68u;
inline constexpr uint32_t OpInBoundsPtrAccessChain               = 70u;

inline constexpr uint32_t OpDecorate                             = 71u;
inline constexpr uint32_t OpMemberDecorate                       = 72u;
inline constexpr uint32_t OpDecorationGroup                      = 73u;
inline constexpr uint32_t OpGroupDecorate                        = 74u;
inline constexpr uint32_t OpGroupMemberDecorate                  = 75u;

inline constexpr uint32_t OpVectorExtractDynamic                 = 77u;
inline constexpr uint32_t OpVectorShuffle                        = 79u;
inline constexpr uint32_t OpCompositeConstruct                   = 80u;
inline constexpr uint32_t OpCompositeExtract                     = 81u;
inline constexpr uint32_t OpCompositeInsert                      = 82u;
inline constexpr uint32_t OpCopyObject                           = 83u;
inline constexpr uint32_t OpCopyLogical                          = 400u;
inline constexpr uint32_t OpSampledImage                         = 86u;
inline constexpr uint32_t OpImageSampleImplicitLod               = 87u;
inline constexpr uint32_t OpImageSampleExplicitLod               = 88u;
inline constexpr uint32_t OpImageSampleDrefImplicitLod           = 89u;
inline constexpr uint32_t OpImageSampleDrefExplicitLod           = 90u;
inline constexpr uint32_t OpImageSampleProjImplicitLod           = 91u;
inline constexpr uint32_t OpImageSampleProjExplicitLod           = 92u;
inline constexpr uint32_t OpImageSampleProjDrefImplicitLod       = 93u;
inline constexpr uint32_t OpImageSampleProjDrefExplicitLod       = 94u;
inline constexpr uint32_t OpImageFetch                           = 95u;
inline constexpr uint32_t OpImageGather                          = 96u;
inline constexpr uint32_t OpImageDrefGather                      = 97u;
inline constexpr uint32_t OpImageRead                            = 98u;
inline constexpr uint32_t OpImageWrite                           = 99u;
inline constexpr uint32_t OpImage                                = 100u;
inline constexpr uint32_t OpImageQuerySizeLod                    = 103u;
inline constexpr uint32_t OpImageQuerySize                       = 104u;
inline constexpr uint32_t OpImageQueryLod                        = 105u;
inline constexpr uint32_t OpImageQuerySamples                    = 107u;
inline constexpr uint32_t OpConvertFToU                          = 109u;
inline constexpr uint32_t OpConvertUToF                          = 112u;
inline constexpr uint32_t OpUConvert                             = 113u;
inline constexpr uint32_t OpSConvert                             = 114u;
inline constexpr uint32_t OpConvertUToPtr                        = 120u;
inline constexpr uint32_t OpBitcast                              = 124u;
inline constexpr uint32_t OpIAdd                                 = 128u;
inline constexpr uint32_t OpISub                                 = 130u;
inline constexpr uint32_t OpIMul                                 = 132u;
inline constexpr uint32_t OpFMul                                 = 133u;
inline constexpr uint32_t OpLogicalOr                            = 166u;
inline constexpr uint32_t OpLogicalAnd                           = 167u;
inline constexpr uint32_t OpLogicalNot                           = 168u;
inline constexpr uint32_t OpSelect                               = 169u;
inline constexpr uint32_t OpIEqual                               = 170u;
inline constexpr uint32_t OpINotEqual                            = 171u;
inline constexpr uint32_t OpUGreaterThan                         = 172u;
inline constexpr uint32_t OpSGreaterThan                         = 173u;
inline constexpr uint32_t OpUGreaterThanEqual                    = 174u;
inline constexpr uint32_t OpSGreaterThanEqual                    = 175u;
inline constexpr uint32_t OpULessThan                            = 176u;
inline constexpr uint32_t OpSLessThan                            = 177u;
inline constexpr uint32_t OpULessThanEqual                       = 178u;
inline constexpr uint32_t OpSLessThanEqual                       = 179u;
inline constexpr uint32_t OpShiftRightLogical                    = 194u;
inline constexpr uint32_t OpShiftLeftLogical                     = 196u;
inline constexpr uint32_t OpBitwiseOr                            = 197u;
inline constexpr uint32_t OpBitwiseAnd                           = 199u;
inline constexpr uint32_t OpNot                                  = 200u;
inline constexpr uint32_t OpDPdx                                 = 207u;

inline constexpr uint32_t OpEmitVertex                           = 218u;
inline constexpr uint32_t OpEndPrimitive                         = 219u;
inline constexpr uint32_t OpControlBarrier                       = 224u;
inline constexpr uint32_t OpMemoryBarrier                        = 225u;
inline constexpr uint32_t OpAtomicLoad                           = 227u;
inline constexpr uint32_t OpAtomicStore                          = 228u;
inline constexpr uint32_t OpAtomicExchange                       = 229u;
inline constexpr uint32_t OpAtomicCompareExchange                = 230u;
inline constexpr uint32_t OpAtomicUMax                           = 237u;
inline constexpr uint32_t OpAtomicXor                            = 242u;
inline constexpr uint32_t OpPhi                                  = 245u;
inline constexpr uint32_t OpLoopMerge                            = 246u;
inline constexpr uint32_t OpSelectionMerge                       = 247u;
inline constexpr uint32_t OpLabel                                = 248u;
inline constexpr uint32_t OpBranch                               = 249u;
inline constexpr uint32_t OpBranchConditional                    = 250u;
inline constexpr uint32_t OpSwitch                               = 251u;
inline constexpr uint32_t OpKill                                 = 252u;
inline constexpr uint32_t OpReturn                               = 253u;
inline constexpr uint32_t OpUnreachable                          = 255u;

inline constexpr uint32_t OpImageSparseSampleImplicitLod         = 305u;
inline constexpr uint32_t OpImageSparseSampleExplicitLod         = 306u;
inline constexpr uint32_t OpImageSparseSampleDrefExplicitLod     = 308u;
inline constexpr uint32_t OpImageSparseSampleProjExplicitLod     = 310u;
inline constexpr uint32_t OpImageSparseSampleProjDrefExplicitLod = 312u;
inline constexpr uint32_t OpImageSparseFetch                     = 313u;
inline constexpr uint32_t OpImageSparseGather                    = 314u;
inline constexpr uint32_t OpImageSparseDrefGather                = 315u;
inline constexpr uint32_t OpImageSparseTexelsResident            = 316u;
inline constexpr uint32_t OpImageSparseRead                      = 320u;
inline constexpr uint32_t OpModuleProcessed                      = 330u;
inline constexpr uint32_t OpExecutionModeId                      = 331u;
inline constexpr uint32_t OpDecorateId                           = 332u;
inline constexpr uint32_t OpGroupNonUniformElect                 = 333u;
inline constexpr uint32_t OpGroupNonUniformBallot                = 339u;
inline constexpr uint32_t OpGroupNonUniformShuffle               = 345u;

// Extension Opcodes
inline constexpr uint32_t OpTerminateInvocation                  = 4416u;
inline constexpr uint32_t OpGroupNonUniformRotateKHR             = 4431u;
inline constexpr uint32_t OpTypeCooperativeMatrixKHR             = 4456u;
inline constexpr uint32_t OpCooperativeMatrixLoadKHR             = 4457u;
inline constexpr uint32_t OpCooperativeMatrixStoreKHR            = 4458u;
inline constexpr uint32_t OpCooperativeMatrixMulAddKHR           = 4459u;
inline constexpr uint32_t OpCooperativeMatrixLengthKHR           = 4460u;
inline constexpr uint32_t OpGroupNonUniformQuadAllKHR            = 5110u;
inline constexpr uint32_t OpGroupNonUniformQuadAnyKHR            = 5111u;
inline constexpr uint32_t OpTypeCooperativeMatrixNV              = 5358u;
inline constexpr uint32_t OpCooperativeMatrixLoadNV              = 5359u;
inline constexpr uint32_t OpCooperativeMatrixStoreNV             = 5360u;
inline constexpr uint32_t OpCooperativeMatrixMulAddNV            = 5361u;
inline constexpr uint32_t OpCooperativeMatrixLengthNV            = 5362u;
inline constexpr uint32_t OpBeginInvocationInterlockEXT          = 5364u;
inline constexpr uint32_t OpEndInvocationInterlockEXT            = 5365u;
inline constexpr uint32_t OpDemoteToHelperInvocation             = 5380u;
inline constexpr uint32_t OpAssumeTrueKHR                        = 5630u;
inline constexpr uint32_t OpExpectKHR                            = 5631u;
inline constexpr uint32_t OpDecorateString                       = 5632u;
inline constexpr uint32_t OpMemberDecorateString                 = 5633u;
inline constexpr uint32_t OpAtomicFMinEXT                        = 5614u;
inline constexpr uint32_t OpAtomicFMaxEXT                        = 5615u;
inline constexpr uint32_t OpAtomicFAddEXT                        = 6035u;

// =============================================================================
// Storage Classes (SpvStorageClass*)
// =============================================================================
inline constexpr uint32_t StorageClassInput                      = 1u;
inline constexpr uint32_t StorageClassUniform                    = 2u;
inline constexpr uint32_t StorageClassOutput                     = 3u;
inline constexpr uint32_t StorageClassWorkgroup                  = 4u;
inline constexpr uint32_t StorageClassPrivate                    = 6u;
inline constexpr uint32_t StorageClassFunction                   = 7u;
inline constexpr uint32_t StorageClassPushConstant               = 9u;
inline constexpr uint32_t StorageClassStorageBuffer              = 12u;
inline constexpr uint32_t StorageClassPhysicalStorageBuffer      = 5349u;

inline constexpr uint32_t AddressingModelPhysicalStorageBuffer64 = 5348u;
inline constexpr uint32_t MemoryAccessAlignedMask                = 0x2u;

// =============================================================================
// Decorations (SpvDecoration*)
// =============================================================================
inline constexpr uint32_t DecorationSpecId                       = 1u;
inline constexpr uint32_t DecorationBlock                        = 2u;
inline constexpr uint32_t DecorationBufferBlock                  = 3u;
inline constexpr uint32_t DecorationArrayStride                  = 6u;
inline constexpr uint32_t DecorationBuiltIn                      = 11u;
inline constexpr uint32_t DecorationFlat                         = 14u;
inline constexpr uint32_t DecorationSample                       = 17u;
inline constexpr uint32_t DecorationNonWritable                  = 24u;
inline constexpr uint32_t DecorationLocation                     = 30u;
inline constexpr uint32_t DecorationComponent                    = 31u;
inline constexpr uint32_t DecorationBinding                      = 33u;
inline constexpr uint32_t DecorationDescriptorSet                = 34u;
inline constexpr uint32_t DecorationOffset                       = 35u;
inline constexpr uint32_t DecorationXfbBuffer                    = 36u;
inline constexpr uint32_t DecorationXfbStride                    = 37u;
inline constexpr uint32_t DecorationFPFastMathMode               = 40u;
inline constexpr uint32_t DecorationNoContraction                = 42u;

// =============================================================================
// Execution Modes (SpvExecutionMode*)
// =============================================================================
inline constexpr uint32_t ExecutionModeEarlyFragmentTests        = 9u;
inline constexpr uint32_t ExecutionModeXfb                       = 11u;
inline constexpr uint32_t ExecutionModeDepthReplacing            = 12u;
inline constexpr uint32_t ExecutionModeDepthGreater              = 14u;
inline constexpr uint32_t ExecutionModeDepthLess                 = 15u;
inline constexpr uint32_t ExecutionModeLocalSize                 = 17u;
inline constexpr uint32_t ExecutionModeLocalSizeId               = 38u;
inline constexpr uint32_t ExecutionModeQuadDerivativesKHR        = 5088u;
inline constexpr uint32_t ExecutionModeRequireFullQuadsKHR       = 5089u;
inline constexpr uint32_t ExecutionModeMaximallyReconvergesKHR   = 6023u;
inline constexpr uint32_t ExecutionModeFPFastMathDefault         = 6028u;

// =============================================================================
// Capabilities (SpvCapability*)
// =============================================================================
inline constexpr uint32_t CapInt64                               = 11u;
inline constexpr uint32_t CapUniformBufferArrayDynamicIndexing    = 28u;
inline constexpr uint32_t CapStorageBufferArrayDynamicIndexing    = 30u;
inline constexpr uint32_t CapSampleRateShading                    = 35u;
inline constexpr uint32_t CapGroupNonUniform                      = 61u;
inline constexpr uint32_t CapGroupNonUniformBallot                = 64u;
inline constexpr uint32_t CapGroupNonUniformShuffle               = 65u;
inline constexpr uint32_t CapQuadControlKHR                       = 5087u;
inline constexpr uint32_t CapUniformBufferArrayNonUniformIndexing = 5306u;
inline constexpr uint32_t CapStorageBufferArrayNonUniformIndexing = 5308u;
inline constexpr uint32_t CapPhysicalStorageBufferAddresses       = 5347u;
inline constexpr uint32_t CapCooperativeMatrixNV                  = 5357u;
inline constexpr uint32_t CapExpectAssumeKHR                      = 5629u;
inline constexpr uint32_t CapCooperativeMatrixKHR                 = 6022u;
inline constexpr uint32_t CapGroupNonUniformRotateKHR             = 6026u;
inline constexpr uint32_t CapFloatControls2                       = 6029u;

// =============================================================================
// BuiltIns (SpvBuiltIn*)
// =============================================================================
inline constexpr uint32_t BuiltInPosition                        = 0u;
inline constexpr uint32_t BuiltInPointSize                       = 1u;
inline constexpr uint32_t BuiltInClipDistance                    = 3u;
inline constexpr uint32_t BuiltInCullDistance                    = 4u;
inline constexpr uint32_t BuiltInPrimitiveId                     = 7u;
inline constexpr uint32_t BuiltInLayer                           = 9u;
inline constexpr uint32_t BuiltInViewportIndex                   = 10u;
inline constexpr uint32_t BuiltInFragCoord                       = 15u;
inline constexpr uint32_t BuiltInSampleId                        = 18u;
inline constexpr uint32_t BuiltInSamplePosition                  = 19u;
inline constexpr uint32_t BuiltInFragDepth                       = 22u;
inline constexpr uint32_t BuiltInSubgroupSize                    = 36u;
inline constexpr uint32_t BuiltInSubgroupLocalInvocationId       = 41u;
inline constexpr uint32_t BuiltInBaryCoordNoPerspAMD             = 4992u;
inline constexpr uint32_t BuiltInBaryCoordNoPerspCentroidAMD     = 4993u;
inline constexpr uint32_t BuiltInBaryCoordNoPerspSampleAMD       = 4994u;
inline constexpr uint32_t BuiltInBaryCoordSmoothAMD              = 4995u;
inline constexpr uint32_t BuiltInBaryCoordSmoothCentroidAMD      = 4996u;
inline constexpr uint32_t BuiltInBaryCoordSmoothSampleAMD        = 4997u;
inline constexpr uint32_t BuiltInPrimitiveShadingRateKHR         = 4432u;
inline constexpr uint32_t BuiltInShadingRateKHR                  = 4444u;
inline constexpr uint32_t BuiltInFullyCoveredEXT                 = 5264u;
inline constexpr uint32_t BuiltInBaryCoordKHR                    = 5286u;
inline constexpr uint32_t BuiltInBaryCoordNoPerspKHR             = 5287u;

// =============================================================================
// Scope, Dim, ImageOperands Masks
// =============================================================================
inline constexpr uint32_t ScopeWorkgroup                         = 2u;
inline constexpr uint32_t ScopeSubgroup                          = 3u;

inline constexpr uint32_t Dim2D                                  = 1u;

inline constexpr uint32_t ImgOpBiasMask                          = 0x0001u;
inline constexpr uint32_t ImgOpLodMask                           = 0x0002u;
inline constexpr uint32_t ImgOpGradMask                          = 0x0004u;
inline constexpr uint32_t ImgOpConstOffsetMask                   = 0x0008u;
inline constexpr uint32_t ImgOpOffsetMask                        = 0x0010u;
inline constexpr uint32_t ImgOpConstOffsetsMask                  = 0x0020u;
inline constexpr uint32_t ImgOpSampleMask                        = 0x0040u;
inline constexpr uint32_t ImgOpMinLodMask                        = 0x0080u;
inline constexpr uint32_t ImgOpMakeTexelAvailableMask            = 0x0100u;
inline constexpr uint32_t ImgOpMakeTexelVisibleMask              = 0x0200u;
inline constexpr uint32_t ImgOpOffsetsMask                       = 0x10000u;

// Predicate helpers for instruction ranges
constexpr bool is_type_op(uint32_t op) noexcept {
    return op >= OpTypeVoid && op <= OpTypeForwardPointer;
}
constexpr bool is_atomic_op(uint32_t op) noexcept {
    return (op >= OpAtomicLoad && op <= OpAtomicXor) ||
           op == OpAtomicFMinEXT || op == OpAtomicFMaxEXT || op == OpAtomicFAddEXT;
}
constexpr bool is_block_or_terminator_op(uint32_t op) noexcept {
    return op >= OpLabel && op <= OpUnreachable;
}

} // namespace sm_spv
