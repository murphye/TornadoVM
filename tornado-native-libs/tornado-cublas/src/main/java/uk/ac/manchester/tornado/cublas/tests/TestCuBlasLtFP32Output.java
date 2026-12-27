/*
 * Copyright (c) 2026, APT Group, Department of Computer Science,
 * The University of Manchester.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 *
 */
package uk.ac.manchester.tornado.cublas.tests;

import java.util.Random;

import uk.ac.manchester.tornado.api.TaskGraph;
import uk.ac.manchester.tornado.api.TornadoExecutionPlan;
import uk.ac.manchester.tornado.api.enums.DataTransferMode;
import uk.ac.manchester.tornado.api.exceptions.TornadoExecutionPlanException;
import uk.ac.manchester.tornado.api.types.HalfFloat;
import uk.ac.manchester.tornado.api.types.arrays.ByteArray;
import uk.ac.manchester.tornado.api.types.arrays.FloatArray;
import uk.ac.manchester.tornado.api.types.arrays.HalfFloatArray;
import uk.ac.manchester.tornado.cublas.CuBlasLt;
import uk.ac.manchester.tornado.cublas.enums.CuBlasOperation;
import uk.ac.manchester.tornado.cublas.provider.CuBlasLtLibraryProvider;
import uk.ac.manchester.tornado.cublas.provider.HipBlasLtLibraryProvider;

/**
 * Verifies {@link CuBlasLt#ltMatmulFP16ToFP32}, {@link CuBlasLt#ltMatmulFP16ToFP32At},
 * {@link CuBlasLt#ltMatmulFP8ToFP32}, and {@link CuBlasLt#ltMatmulFP8ToFP32At} on CUDA (cuBLASLt)
 * and HIP (hipBLASLt), including outputs exceeding the FP16 maximum (65,504) and side-by-side
 * sub-block writes into one FP32 output buffer.
 *
 * <p>
 * How to run?
 * </p>
 * <code>
 * tornado -m tornado.cublas/uk.ac.manchester.tornado.cublas.tests.TestCuBlasLtFP32Output [m] [k]
 * </code>
 */
public class TestCuBlasLtFP32Output {

    private static float decodeE4M3(byte raw) {
        int b = raw & 0xFF;
        int sign = (b >>> 7) & 1;
        int exp = (b >>> 3) & 0xF;
        int man = b & 0x7;
        float val;
        if (exp == 0) {
            val = (man / 8.0f) * (1.0f / 64.0f);
        } else if (exp == 15 && man == 7) {
            return Float.NaN;
        } else {
            val = (1.0f + man / 8.0f) * (float) Math.pow(2.0, exp - 7);
        }
        return sign == 1 ? -val : val;
    }

    private static byte encodeSimpleE4M3(int idx) {
        // Exact E4M3 values in {-2.0, -1.5, -1.0, -0.5, 0.5, 1.0, 1.5, 2.0}
        int[] codes = { 0xC0, 0xBC, 0xB8, 0xB0, 0x30, 0x38, 0x3C, 0x40 };
        return (byte) codes[Math.floorMod(idx, codes.length)];
    }

    public static void main(String[] args) throws TornadoExecutionPlanException {
        final int m = (args.length > 0) ? Integer.parseInt(args[0]) : 128;
        final int k = (args.length > 1) ? Integer.parseInt(args[1]) : 256;
        final int n0 = 96;
        final int n1 = 64;
        final int ldc = n0 + n1;
        final int opT = CuBlasOperation.CUBLAS_OP_T.operation();
        final int opN = CuBlasOperation.CUBLAS_OP_N.operation();

        boolean fp8Supported = CuBlasLtLibraryProvider.supportsFP8() || HipBlasLtLibraryProvider.supportsFP8();
        System.out.println("cuBLASLt available=" + CuBlasLtLibraryProvider.isAvailable() + ", hipBLASLt available=" + HipBlasLtLibraryProvider.isAvailable() + ", fp8Supported=" + fp8Supported);

        // 1. FP16 -> FP32 (scaled so outputs exceed FP16 max 65,504) + At sub-block writes.
        HalfFloatArray x16 = new HalfFloatArray(m * k);
        HalfFloatArray w0 = new HalfFloatArray(n0 * k);
        HalfFloatArray w1 = new HalfFloatArray(n1 * k);
        FloatArray cSingle = new FloatArray(m * n0);
        FloatArray cAt = new FloatArray(m * ldc);
        Random random = new Random(13);
        for (int i = 0; i < m * k; i++) {
            x16.set(i, new HalfFloat(16.0f + (random.nextFloat() - 0.5f)));
        }
        for (int i = 0; i < n0 * k; i++) {
            w0.set(i, new HalfFloat(20.0f + (random.nextFloat() - 0.5f)));
        }
        for (int i = 0; i < n1 * k; i++) {
            w1.set(i, new HalfFloat((random.nextFloat() - 0.5f) * 2.0f));
        }

        TaskGraph fp16Graph = new TaskGraph("ltFp16ToFp32") //
                .transferToDevice(DataTransferMode.EVERY_EXECUTION, x16, w0, w1) //
                .libraryTask("single", CuBlasLt::ltMatmulFP16ToFP32, opT, opN, n0, m, k, 1.0f, w0, k, x16, k, 0.0f, cSingle, n0) //
                .libraryTask("block0", CuBlasLt::ltMatmulFP16ToFP32At, opT, opN, n0, m, k, 1.0f, w0, k, x16, k, 0.0f, cAt, ldc, 0) //
                .libraryTask("block1", CuBlasLt::ltMatmulFP16ToFP32At, opT, opN, n1, m, k, 1.0f, w1, k, x16, k, 0.0f, cAt, ldc, n0) //
                .transferToHost(DataTransferMode.EVERY_EXECUTION, cSingle, cAt);

        try (TornadoExecutionPlan plan = new TornadoExecutionPlan(fp16Graph.snapshot())) {
            plan.execute();
        }

        for (int r = 0; r < m; r++) {
            for (int col = 0; col < ldc; col++) {
                HalfFloatArray w = col < n0 ? w0 : w1;
                int row = col < n0 ? col : col - n0;
                float expected = 0.0f;
                for (int p = 0; p < k; p++) {
                    expected += x16.get(r * k + p).getFloat32() * w.get(row * k + p).getFloat32();
                }
                float actualAt = cAt.get(r * ldc + col);
                if (!Float.isFinite(actualAt) || Math.abs(expected - actualAt) > 1e-3f * Math.max(1.0f, Math.abs(expected))) {
                    throw new AssertionError("FP16->FP32 At mismatch at (" + r + "," + col + "): expected " + expected + ", got " + actualAt);
                }
                if (col < n0) {
                    float actualSingle = cSingle.get(r * n0 + col);
                    if (Math.abs(expected - actualSingle) > 1e-3f * Math.max(1.0f, Math.abs(expected))) {
                        throw new AssertionError("FP16->FP32 mismatch at (" + r + "," + col + "): expected " + expected + ", got " + actualSingle);
                    }
                }
            }
        }
        System.out.println("FP16->FP32 and FP16->FP32At passed (sample value=" + cSingle.get(0) + " > 65504)");

        // 2. FP8 E4M3 -> FP32 + At sub-block writes (when supported on active GPU).
        if (!fp8Supported) {
            System.out.println("FP8 not supported on active device; skipping FP8->FP32 check.");
            return;
        }
        ByteArray x8 = new ByteArray(m * k);
        ByteArray w80 = new ByteArray(n0 * k);
        ByteArray w81 = new ByteArray(n1 * k);
        FloatArray c8Single = new FloatArray(m * n0);
        FloatArray c8At = new FloatArray(m * ldc);
        for (int i = 0; i < m * k; i++) {
            x8.set(i, encodeSimpleE4M3(i * 3 + 1));
        }
        for (int i = 0; i < n0 * k; i++) {
            w80.set(i, encodeSimpleE4M3(i * 5 + 2));
        }
        for (int i = 0; i < n1 * k; i++) {
            w81.set(i, encodeSimpleE4M3(i * 7 + 3));
        }

        TaskGraph fp8Graph = new TaskGraph("ltFp8ToFp32") //
                .transferToDevice(DataTransferMode.EVERY_EXECUTION, x8, w80, w81) //
                .libraryTask("single", CuBlasLt::ltMatmulFP8ToFP32, opT, opN, n0, m, k, 1.0f, w80, k, x8, k, 0.0f, c8Single, n0) //
                .libraryTask("block0", CuBlasLt::ltMatmulFP8ToFP32At, opT, opN, n0, m, k, 1.0f, w80, k, x8, k, 0.0f, c8At, ldc, 0) //
                .libraryTask("block1", CuBlasLt::ltMatmulFP8ToFP32At, opT, opN, n1, m, k, 1.0f, w81, k, x8, k, 0.0f, c8At, ldc, n0) //
                .transferToHost(DataTransferMode.EVERY_EXECUTION, c8Single, c8At);

        try (TornadoExecutionPlan plan = new TornadoExecutionPlan(fp8Graph.snapshot())) {
            plan.execute();
        }

        for (int r = 0; r < m; r++) {
            for (int col = 0; col < ldc; col++) {
                ByteArray w = col < n0 ? w80 : w81;
                int row = col < n0 ? col : col - n0;
                float expected = 0.0f;
                for (int p = 0; p < k; p++) {
                    expected += decodeE4M3(x8.get(r * k + p)) * decodeE4M3(w.get(row * k + p));
                }
                float actualAt = c8At.get(r * ldc + col);
                if (!Float.isFinite(actualAt) || Math.abs(expected - actualAt) > 1e-2f * Math.max(1.0f, Math.abs(expected))) {
                    throw new AssertionError("FP8->FP32 At mismatch at (" + r + "," + col + "): expected " + expected + ", got " + actualAt);
                }
                if (col < n0) {
                    float actualSingle = c8Single.get(r * n0 + col);
                    if (Math.abs(expected - actualSingle) > 1e-2f * Math.max(1.0f, Math.abs(expected))) {
                        throw new AssertionError("FP8->FP32 mismatch at (" + r + "," + col + "): expected " + expected + ", got " + actualSingle);
                    }
                }
            }
        }
        System.out.println("FP8->FP32 and FP8->FP32At passed!");
    }
}
