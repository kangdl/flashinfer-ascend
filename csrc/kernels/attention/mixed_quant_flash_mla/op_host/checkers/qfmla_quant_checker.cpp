/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file qfmla_quant_checker.cpp
 * \brief Checker for quant_mode, q_descale, k_descale ( 全量化参数组)
 */

#include <graph/utils/type_utils.h>
#include "log/log.h"
#include "log/error_code.h"
#include "err/ops_err.h"
#include "../qfmla_tiling_info.h"
#include "../qfmla_tiling_info_parser.h"
#include "qfmla_quant_checker.h"

namespace optiling {
namespace mixed_quant_flash_mla {

using std::string;
using namespace ge;
using namespace Ops::Base;

// ============================================================================
// SinglePara
// ============================================================================

ge::graphStatus QuantChecker::CheckSingleParaQuantMode(const QfmlaTilingInfo& qfmlaInfo)
{
    // quant_mode: 仅支持 2 (MLA_A16C4_MXFP4_PERBLOCK32)
    OP_CHECK_IF(qfmlaInfo.quantMode != QfmlaQuantMode::MLA_A16C4_MXFP4_PERBLOCK32,
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
                    qfmlaInfo.opName, "quant_mode", std::to_string(static_cast<int64_t>(qfmlaInfo.quantMode)).c_str(),
                    "quant_mode must be 2 (MLA_A16C4_MXFP4_PERBLOCK32)"),
                return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus QuantChecker::CheckSinglePara(const QfmlaTilingInfo& qfmlaInfo)
{
    // A16C4: Q 为 BF16 不量化, KV scale 内联 COMBINE 行, 无 descale 输入,
    // 故 descale 的 dtype/format/shape 无需校验, 存在性由 CheckParaExistence 判空。
    return CheckSingleParaQuantMode(qfmlaInfo);
}

// ============================================================================
// ParaExistence
// ============================================================================

ge::graphStatus QuantChecker::CheckParaExistence(const QfmlaTilingInfo& qfmlaInfo)
{
    // q_descale/k_descale 必须为空（Q 不量化, K scale 内联 COMBINE 行）。
    // 框架对未传入的 OPTIONAL 输入生成空 placeholder（desc 非空但 shape 为空），须按 shape 判空。
    auto isAbsent = [](const QfmlaTensorInfo& t) {
        return t.desc == nullptr || t.shape == nullptr ||
               t.shape->GetStorageShape().GetDimNum() == 0 || t.shape->GetStorageShape().GetShapeSize() == 0;
    };
    OP_CHECK_IF(!isAbsent(qfmlaInfo.opParamInfo.qDescale),
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(qfmlaInfo.opName, Q_DESCALE_NAME, "provided",
                                                      "q_descale must not be provided "
                                                      "(A16C4: Q is BF16, no quantization)"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(!isAbsent(qfmlaInfo.opParamInfo.kDescale),
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(qfmlaInfo.opName, K_DESCALE_NAME, "provided",
                                                      "k_descale must not be provided "
                                                      "(A16C4: E8M0 scale is inline in COMBINE_C4 cache row)"),
                return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

// ============================================================================
// Feature — q/k dtype 与 quant_mode 精确匹配
// ============================================================================

ge::graphStatus QuantChecker::CheckFeature(const QfmlaTilingInfo& qfmlaInfo)
{
    // q/k_cache dtype 校验已在 CommonChecker::CheckSingleParaDtype 中完成, 此处不重复
    (void)qfmlaInfo;
    return ge::GRAPH_SUCCESS;
}

// ============================================================================
// MultiPara
// ============================================================================

ge::graphStatus QuantChecker::CheckMultiPara(const QfmlaTilingInfo& qfmlaInfo)
{
    // A16C4 无 descale 输入, 无跨参数 shape 一致性约束
    (void)qfmlaInfo;
    return ge::GRAPH_SUCCESS;
}

} // namespace mixed_quant_flash_mla
} // namespace optiling
