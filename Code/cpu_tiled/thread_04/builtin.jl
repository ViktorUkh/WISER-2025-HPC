using Random
using Statistics
using Printf
using BenchmarkTools
using LinearAlgebra
using LinearAlgebra.BLAS

# Set BLAS threads
BLAS.set_num_threads(4)
println("BLAS threads: ", BLAS.get_num_threads())

# User inputs
print("Enter the number of rows of matrix A (m): ")
m = parse(Int, readline())

print("Enter the number of columns of matrix A / rows of matrix B (k): ")
k = parse(Int, readline())

print("Enter the number of columns of matrix B (n): ")
n = parse(Int, readline())

print("Enter the tile size: ")
tile_size = parse(Int, readline())

flops = 2.0 * m * n * k
times_tiled_builtin = Float64[]

println("\nRun | Tiled Built-in Matrix×Matrix Time (s)")
println("-------------------------------------------")

function tiled_builtin_matmul(A, B, tile_size)
    m, k = size(A)
    _, n = size(B)
    C = zeros(Float64, m, n)

    for ii in 1:tile_size:m
        i_max = min(ii + tile_size - 1, m)
        for jj in 1:tile_size:n
            j_max = min(jj + tile_size - 1, n)
            C_block = @view C[ii:i_max, jj:j_max]

            # Initialize C_block to zeros for accumulation within this tile column
            fill!(C_block, 0.0)

            for kk in 1:tile_size:k
                k_max = min(kk + tile_size - 1, k)

                A_block = @view A[ii:i_max, kk:k_max]
                B_block = @view B[kk:k_max, jj:j_max]

                # Built-in multiplication for tile blocks
                C_block .+= A_block * B_block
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

    bench = @benchmark tiled_builtin_matmul($A, $B, $tile_size)
    time_sec = minimum(bench.times) / 1e9
    push!(times_tiled_builtin, time_sec)

    @printf("%3d | %28.15f\n", i, time_sec)

    global last_A = A
    global last_B = B
    global last_C = tiled_builtin_matmul(A, B, tile_size)
end

avg_time = mean(times_tiled_builtin)
gflops = (flops / avg_time) / 1e9
builtin_result = last_A * last_B

println("\nAverage Tiled Built-in Matrix×Matrix Time: ", @sprintf("%.15f seconds", avg_time))
println("Average GFLOPS (Tiled Built-in): ", @sprintf("%.3f", gflops))
println("Are tiled and built-in results approximately equal? ", isapprox(last_C, builtin_result))
println("Tile size used: ", tile_size)
