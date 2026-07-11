using Random
using Statistics
using Printf
using BenchmarkTools
using LinearAlgebra
using LinearAlgebra.BLAS

# Set BLAS to 1 thread
BLAS.set_num_threads(6)
println("BLAS threads: ", BLAS.get_num_threads())

print("Enter the number of rows of matrix A (m): ")
m = parse(Int, readline())

print("Enter the number of columns of matrix A / rows of matrix B (k): ")
k = parse(Int, readline())

print("Enter the number of columns of matrix B (n): ")
n = parse(Int, readline())

flops = 2.0 * m * n * k
times_builtin = Float64[]

println("\nRun | Built-in Matrix×Matrix Time (s)")
println("------------------------------------")

last_A = nothing
last_B = nothing

for i in 1:10
    A = rand(1.0:0.01:10.0, m, k)
    B = rand(1.0:0.01:10.0, k, n)

    bench = @benchmark $A * $B
    time_sec = minimum(bench.times) / 1e9

    push!(times_builtin, time_sec)
    @printf("%3d | %24.15f\n", i, time_sec)

    global last_A = A
    global last_B = B
end

avg_time_builtin = mean(times_builtin)
gflops_builtin = (flops / avg_time_builtin) / 1e9

println("\nAverage Built-in Matrix×Matrix Time: ", @sprintf("%.15f seconds", avg_time_builtin))
println("Average GFLOPS (Built-in only): ", @sprintf("%.3f", gflops_builtin))
