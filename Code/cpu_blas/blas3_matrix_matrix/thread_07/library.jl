using Random
using Statistics
using Printf
using BenchmarkTools
using LinearAlgebra
using LinearAlgebra.BLAS  # for gemm!

# Force BLAS to 1 thread
BLAS.set_num_threads(7)
println("BLAS threads: ", BLAS.get_num_threads())

print("Enter the number of rows of matrix A (m): ")
m = parse(Int, readline())

print("Enter the number of columns of matrix A / rows of matrix B (k): ")
k = parse(Int, readline())

print("Enter the number of columns of matrix B (n): ")
n = parse(Int, readline())

flops = 2.0 * m * n * k
times_gemm = Float64[]

println("\nRun | BLAS gemm! Time (s)")
println("-------------------------")

# Pre-allocate output matrix once
C = zeros(Float64, m, n)

last_A = nothing
last_B = nothing

for i in 1:10
    A = rand(1.0:0.01:10.0, m, k)
    B = rand(1.0:0.01:10.0, k, n)

    bench = @benchmark BLAS.gemm!('N', 'N', 1.0, $A, $B, 0.0, $C)
    time_sec = minimum(bench.times) / 1e9

    push!(times_gemm, time_sec)
    @printf("%3d | %24.15f\n", i, time_sec)

    global last_A = A
    global last_B = B
end

avg_time_gemm = mean(times_gemm)
gflops_gemm = (flops / avg_time_gemm) / 1e9

println("\nAverage BLAS gemm! Time: ", @sprintf("%.15f seconds", avg_time_gemm))
println("Average GFLOPS (BLAS gemm!): ", @sprintf("%.3f", gflops_gemm))
