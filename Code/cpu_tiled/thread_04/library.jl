using Random
using Statistics
using Printf
using BenchmarkTools
using LinearAlgebra
using LinearAlgebra.BLAS  # for gemm!

# Force BLAS to 4 threads
BLAS.set_num_threads(4)
println("BLAS threads: ", BLAS.get_num_threads())

print("Enter the number of rows of matrix A (m): ")
m = parse(Int, readline())

print("Enter the number of columns of matrix A / rows of matrix B (k): ")
k = parse(Int, readline())

print("Enter the number of columns of matrix B (n): ")
n = parse(Int, readline())

print("Enter the tile size: ")
tile_size = parse(Int, readline())

flops = 2.0 * m * n * k
times_gemm_tiled = Float64[]

println("\nRun | Tiled BLAS gemm! Time (s)")
println("-------------------------------")

# Tiled BLAS gemm! function
function tiled_gemm!(A, B, tile_size)
    C = zeros(Float64, size(A,1), size(B,2))
    m, k = size(A)
    _, n = size(B)

    @inbounds for ii in 1:tile_size:m
        i_max = min(ii + tile_size - 1, m)
        for jj in 1:tile_size:n
            j_max = min(jj + tile_size - 1, n)
            for kk in 1:tile_size:k
                k_max = min(kk + tile_size - 1, k)

                A_block = @view A[ii:i_max, kk:k_max]
                B_block = @view B[kk:k_max, jj:j_max]
                C_block = @view C[ii:i_max, jj:j_max]

                # Accumulate product into C_block
                BLAS.gemm!('N', 'N', 1.0, A_block, B_block, 1.0, C_block)
            end
        end
    end

    return C
end

last_A = nothing
last_B = nothing
last_C = nothing

for i in 1:10
    A = rand(1.0:0.01:10.0, m, k)
    B = rand(1.0:0.01:10.0, k, n)

    bench = @benchmark tiled_gemm!($A, $B, $tile_size)
    time_sec = minimum(bench.times) / 1e9

    push!(times_gemm_tiled, time_sec)
    @printf("%3d | %26.15f\n", i, time_sec)

    global last_A = A
    global last_B = B
    global last_C = tiled_gemm!(A, B, tile_size)
end

avg_time = mean(times_gemm_tiled)
gflops = (flops / avg_time) / 1e9
builtin_result = last_A * last_B

println("\nAverage Tiled BLAS gemm! Time: ", @sprintf("%.15f seconds", avg_time))
println("Average GFLOPS (Tiled BLAS gemm!): ", @sprintf("%.3f", gflops))
println("Are tiled and built-in results approximately equal? ", isapprox(last_C, builtin_result))
println("Tile size used: ", tile_size)
