/*
 * SPDX-License-Identifier: Apache-2.0
 *
 * NOTICE OF MODIFICATION (Apache License 2.0, Section 4(b))
 *
 * This file is a MODIFIED copy of a third-party source vendored under
 * third_party/spqlios/. It is distributed under the Apache License,
 * Version 2.0; see third_party/spqlios/LICENSE for the full license
 * text.
 *
 * Upstream origin:
 *   SPQLIOS FFT, Copyright 2016 Nicolas Gama et al., https://github.com/tfhe/tfhe
 *   MOSFHET, Copyright 2022 Antonio Guimaraes et al., https://github.com/antoniocgj/MOSFHET
 *   as distributed in antoniocgj/Fast-Amortized-Bootstrapping, commit 8938ab5bd42a80c93ed5ee4caef36efbb01bf7ef
 *
 * Modifications by DyadocHE (Copyright 2026 Songyu Wu):
 *   - Decoupled from mosfhet.h and <assert.h> for standalone compilation,
 *     removing MOSFHET's FFT_Processor_Spqlios wrapper struct and execute_*
 *     declarations.
 *   - Declared delete_fft_table / delete_ifft_table.
 */

#pragma once

#include <stddef.h>
#include <stdint.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

#ifdef __cplusplus
extern "C" {
#endif

void* safe_malloc(size_t size);
void* safe_aligned_malloc(size_t size);

void* new_fft_table(int32_t n);
void* new_ifft_table(int32_t n);
void delete_fft_table(void* table);
void delete_ifft_table(void* table);
double* fft_table_get_buffer(const void* table);
double* ifft_table_get_buffer(const void* table);
void fft(const void* table, double* data);
void ifft(const void* table, double* data);
void fft_model(const void* table);
void ifft_model(void* table);

#ifdef __cplusplus
}
#endif
