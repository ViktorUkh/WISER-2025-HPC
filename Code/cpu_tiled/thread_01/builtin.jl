using Random
using Statistics
using Printf
using BenchmarkTools
using LinearAlgebra

# Set BLAS to 1 thread (optional)
using LinearAlgebra.BLAS
BLAS.set_num_threads(1)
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

# Built-in tiled multiplication using built-in `*` on tiles
function tiled_builtin_matmul(A, B, tile_size)
    m, k = size(A)
    _, n = size(B)
    C = zeros(m, n)

    for ii in 1:tile_size:m
        for jj in 1:tile_size:n
            # initialize temp tile accumulator
            temp = zeros(min(tile_size, m - ii + 1), min(tile_size, n - jj + 1))

            for kk in 1:tile_size:k
                i_max = min(ii + tile_size - 1, m)
                j_max = min(jj + tile_size - 1, n)
                k_max = min(kk + tile_size - 1, k)

                A_block = @view A[ii:i_max, kk:k_max]
                B_block = @view B[kk:k_max, jj:j_max]

                # multiply tile blocks and accumulate
                temp .+= A_block * B_block
            end

            # place tile result into output matrix
            C[ii:min(ii+tile_size-1,m), jj:min(jj+tile_size-1,n)] .= temp
        end
    end
    return C
end

# Benchmarking
flops = 2.0 * m * n * k
times_builtin_tiled = Float64[]

println("\nRun | Built-in Tiled Matrix×Matrix Time (s)")
println("-------------------------------------------")

last_A = nothing
last_B = nothing

for i in 1:10
    A = rand(1.0:0.01:10.0, m, k)
    B = rand(1.0:0.01:10.0, k, n)

    bench = @benchmark tiled_builtin_matmul($A, $B, $tile_size)
    time_sec = minimum(bench.times) / 1e9

    push!(times_builtin_tiled, time_sec)
    @printf("%3d | %26.15f\n", i, time_sec)

    global last_A = A
    global last_B = B
end

avg_time_builtin_tiled = mean(times_builtin_tiled)
gflops_builtin_tiled = (flops / avg_time_builtin_tiled) / 1e9

println("\nAverage Built-in Tiled Matrix×Matrix Time: ", @sprintf("%.15f seconds", avg_time_builtin_tiled))
println("Average GFLOPS (Built-in Tiled): ", @sprintf("%.3f", gflops_builtin_tiled))
println("Tile size used: ", tile_size)
