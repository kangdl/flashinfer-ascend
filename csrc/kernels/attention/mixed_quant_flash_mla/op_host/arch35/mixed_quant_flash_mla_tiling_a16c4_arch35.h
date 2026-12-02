/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file mixed_quant_flash_mla_tiling_a16c4_arch35.h
 * \brief MixedQuantFlashMla arch35 tiling implementation (MLA_A16C4_MXFP4_PERBLOCK32)
 *        Q BF16 + KV COMBINE_C4(MXFP4 per-block32), dequant-to-BF16, S2Inner=128。
 *        独立于 FP8 TilingImpl, 不改动既有 FP8 路径。
 */
#ifndef MIXED_QUANT_FLASH_MLA_TILING_IMPL_A16C4_H_
#define MIXED_QUANT_FLASH_MLA_TILING_IMPL_A16C4_H_

#include "register/tilingdata_base.h"
#include "exe_graph/runtime/tiling_context.h"
#include "../qfmla_tiling_info.h"
#include "../mixed_quant_flash_mla_tiling_common.h"
#include "tiling/tiling_api.h"
#include "../../op_kernel/arch35/mixed_quant_flash_mla_tiling_data.h"
#include "../../op_kernel/arch35/mixed_quant_flash_mla_template_tiling_key.h"

namespace optiling {
namespace mixed_quant_flash_mla {

class MixedQuantFlashMlaTilingA16C4Impl : public FiaTilingBase {
public:
    explicit MixedQuantFlashMlaTilingA16C4Impl(gert::TilingContext* context)
        : FiaTilingBase(context)
    {}
    ~MixedQuantFlashMlaTilingA16C4Impl() override = default;

    void InitTilingInfo(TilingInfo* tilingInfo) override;
    bool IsCapable() override;
    ge::graphStatus DoOpTiling() override;

private:
    ge::graphStatus SetPlatMemoryInfo();
    void ComputeTilingData();
    void GenTilingKey();
    void CalcWorkspaceSize();
    void UpdateTilingKeyInfo();
    void SetQfmlaTilingData();
    void InitImplParam();
    void PrintAllTilingData();
    void CalcScheduleMode();
    void CalcNumBlocks(uint32_t aicNum);
    void FillTiling();
    ge::graphStatus SetTilingData(MixedQuantFlashMlaTilingData& tilingData);
    bool CheckNeedInitOutput() const;

    MixedQuantFlashMlaTilingData tilingData_;
    QfmlaTilingKeyInfo tilingKeyInfo_;
    QfmlaPlatFormInfo platformInfo_;
    uint32_t sOuterFactor_ = 0;
    uint32_t sInnerFactor_ = 0;
    bool cuSeqLenQFlag_ = false;
    bool seqUsedQFlag_ = false;
    uint64_t tilingKey_ = 0;
    uint64_t workspaceSize_ = 0;
    ScheduleMode scheduleMode_ = ScheduleMode::BATCH_MODE;
    uint32_t numBlocks_ = 0;

    QfmlaTilingInfo* qfmlaInfo_ = nullptr;
};

} // namespace mixed_quant_flash_mla
} // namespace optiling
#endif // MIXED_QUANT_FLASH_MLA_TILING_IMPL_A16C4_H_