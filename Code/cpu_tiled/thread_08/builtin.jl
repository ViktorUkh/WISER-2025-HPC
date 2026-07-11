using Random
using Statistics
using Printf
using BenchmarkTools
using LinearAlgebra

# Set BLAS threads
BLAS.set_num_threads(8)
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

times_builtin = Float64[]
times_tiled = Float64[]

println("\nRun | Built-in Matrix×Matrix Time (s)")
println("------------------------------------")

last_A = nothing
last_B = nothing
last_C_tiled = nothing

for i in 1:10
    A = rand(1.0:0.01:10.0, m, k)
    B = rand(1.0:0.01:10.0, k, n)

    # Benchmark raw built-in multiplication
    bench = @benchmark $A * $B
    time_sec = minimum(bench.times) / 1e9
    push!(times_builtin, time_sec)

    # Manually tiled multiplication using built-in on blocks
    function tiled_builtin_matmul(A, B, tile_size)
        m, k = size(A)
        _, n = size(B)
        C = zeros(Float64, m, n)

        for ii in 1:tile_size:m
            i_max = min(ii + tile_size - 1, m)
            for jj in 1:tile_size:n
                j_max = min(jj + tile_size - 1, n)
                for kk in 1:tile_size:k
                    k_max = min(kk + tile_size - 1, k)
                    C[ii:i_max, jj:j_max] .+= A[ii:i_max, kk:k_max] * B[kk:k_max, jj:j_max]
                end
            end
        end
        return C
    end

    time_tiled = @belapsed tiled_builtin_matmul($A, $B, $tile_size)
    push!(times_tiled, time_tiled)

    @printf("%3d | %24.15f (built-in), %24.15f (tiled)\n", i, time_sec, time_tiled)

    global last_A = A
    global last_B = B
    global last_C_tiled = tiled_builtin_matmul(A, B, tile_size)
end

avg_time_builtin = mean(times_builtin)
avg_time_tiled = mean(times_tiled)

gflops_builtin = (flops / avg_time_builtin) / 1e9
gflops_tiled = (flops / avg_time_tiled) / 1e9

builtin_result = last_A * last_B

println("\nAverage Built-in Matrix×Matrix Time: ", @sprintf("%.15f seconds", avg_time_builtin))
println("Average GFLOPS (Built-in only): ", @sprintf("%.3f", gflops_builtin))

println("\nAverage Tiled Built-in Matrix×Matrix Time: ", @sprintf("%.15f seconds", avg_time_tiled))
println("Average GFLOPS (Tiled Built-in): ", @sprintf("%.3f", gflops_tiled))

println("Are tiled and built-in results approximately equal? ", isapprox(last_C_tiled, builtin_result))
println("Tile size used: ", tile_size)
