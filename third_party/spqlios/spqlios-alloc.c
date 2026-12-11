/*
 * SPDX-License-Identifier: Apache-2.0
 *
 * Copyright 2026 Songyu Wu
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 *
 * New standalone file added by DyadocHE providing safe_malloc and
 * safe_aligned_malloc for the vendored SPQLIOS sources (replacing the
 * helper implementations from MOSFHET's src/misc.c).
 */

#include "spqlios-fft.h"

#include <stdio.h>
#include <stdlib.h>

void* safe_malloc(size_t size) {
  void* result = malloc(size);
  if (result == NULL) {
    fprintf(stderr, "SPQLIOS allocation failed (%zu bytes)\n", size);
    abort();
  }
  return result;
}

void* safe_aligned_malloc(size_t size) {
  void* result = NULL;
  if (posix_memalign(&result, 64, size) != 0) {
    fprintf(stderr, "SPQLIOS aligned allocation failed (%zu bytes)\n", size);
    abort();
  }
  return result;
}

