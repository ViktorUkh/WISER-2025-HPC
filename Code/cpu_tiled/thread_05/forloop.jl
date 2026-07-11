using Random
using Statistics
using Printf
using BenchmarkTools
using LinearAlgebra

# Get user input
print("Enter the number of rows of matrix A (m): ")
m = parse(Int, readline())

print("Enter the number of columns of matrix A / rows of matrix B (k): ")
k = parse(Int, readline())

print("Enter the number of columns of matrix B (n): ")
n = parse(Int, readline())

print("Enter the tile size: ")
tile_size = parse(Int, readline())

flops = 2.0 * m * n * k
times_forloop = Float64[]

# Tiled for-loop multiplication
function matmat_forloop_tiled(A, B, tile_size)
    m, k = size(A)
    _, n = size(B)
    C = zeros(Float64, m, n)

    @inbounds for ii in 1:tile_size:m
        i_max = min(ii + tile_size - 1, m)
        for jj in 1:tile_size:n
            j_max = min(jj + tile_size - 1, n)
            for kk in 1:tile_size:k
                k_max = min(kk + tile_size - 1, k)
                for i in ii:i_max
                    for j in jj:j_max
                        s = 0.0
                        for p in kk:k_max
                            s += A[i,p] * B[p,j]
                        end
                        C[i,j] += s
                    end
                end
            end
        end
    end
    return C
end

println("\nRun | Tiled For-loop Time (s)")
println("-----------------------------")

last_A = nothing
last_B = nothing
last_C_forloop = nothing

for i in 1:10
    A = rand(1.0:0.01:10.0, m, k)
    B = rand(1.0:0.01:10.0, k, n)

    bench_for = @benchmark matmat_forloop_tiled($A, $B, $tile_size)
    time_for = minimum(bench_for.times) / 1e9
    push!(times_forloop, time_for)

    @printf("%3d | %16.15f\n", i, time_for)

    global last_A = A
    global last_B = B
    global last_C_forloop = matmat_forloop_tiled(A, B, tile_size)
end

avg_time_forloop = mean(times_forloop)
gflops_forloop = (flops / avg_time_forloop) / 1e9

# Compare with built-in multiplication
y_builtin = last_A * last_B

println("\nAverage Tiled For-loop Time: ", @sprintf("%.15f seconds", avg_time_forloop))
println("Average Tiled For-loop GFLOPS: ", @sprintf("%.3f", gflops_forloop))
println("Are tiled and built-in results approximately equal? ", isapprox(last_C_forloop, y_builtin))
println("Number of Threads: ", Base.Threads.nthreads())
println("Tile size used: ", tile_size)
