using Random
using Statistics
using Printf
using BenchmarkTools
using LinearAlgebra
using LinearAlgebra.BLAS

# Force BLAS to use 1 thread
BLAS.set_num_threads(1)
println("BLAS threads: ", BLAS.get_num_threads())

# Input
print("Enter the number of rows of the matrix: ")
rows = parse(Int, readline())

print("Enter the number of columns of the matrix and size of the vector: ")
cols_and_vec = parse(Int, readline())

# FLOP estimate: 2n×m for GEMV
flops = 2.0 * rows * cols_and_vec
times_blas = Float64[]

println("\nRun | BLAS gemv! Time (s)")
println("-------------------------")

last_A = nothing
last_x = nothing
last_y = zeros(Float64, rows)

for i in 1:10
    A = rand(1.0:0.01:10.0, rows, cols_and_vec)
    x = rand(1.0:0.01:10.0, cols_and_vec)
    y = zeros(Float64, rows)

    bench = @benchmark BLAS.gemv!('N', 1.0, $A, $x, 0.0, $y)
    time_sec = minimum(bench.times) / 1e9

    push!(times_blas, time_sec)
    @printf("%3d | %24.15f\n", i, time_sec)

    global last_A = A
    global last_x = x
    global last_y = y
end

avg_time_blas = mean(times_blas)
gflops_blas = (flops / avg_time_blas) / 1e9

println("\nAverage BLAS gemv! Time: ", @sprintf("%.15f seconds", avg_time_blas))
println("Average GFLOPS (BLAS gemv!): ", @sprintf("%.3f", gflops_blas))
