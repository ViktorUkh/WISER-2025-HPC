using Random
using Statistics
using Printf
using BenchmarkTools
using LinearAlgebra

print("Enter the number of rows of the matrix: ")
rows = parse(Int, readline())

print("Enter the number of columns of the matrix and size of the vector: ")
cols_and_vec = parse(Int, readline())

flops = 2.0 * rows * cols_and_vec
times_builtin = Float64[]

function matvec_forloop(A, x)
    y = zeros(Float64, size(A,1))
    @inbounds for i in 1:size(A,1)
        s = 0.0
        for j in 1:size(A,2)
            s += A[i,j] * x[j]
        end
        y[i] = s
    end
    return y
end

println("\nRun | Built-in Time (s)")
println("----------------------")

last_A = nothing
last_x = nothing

for i in 1:10
    A = rand(1.0:0.01:10.0, rows, cols_and_vec)
    x = rand(1.0:0.01:10.0, cols_and_vec)

    bench = @benchmark $A * $x
    time_sec = minimum(bench.times) / 1e9

    push!(times_builtin, time_sec)
    @printf("%3d | %24.15f\n", i, time_sec)

    global last_A = A
    global last_x = x
end

avg_time_builtin = mean(times_builtin)
gflops_builtin = (flops / avg_time_builtin) / 1e9

println("\nAverage Built-in Time: ", @sprintf("%.15f seconds", avg_time_builtin))
println("Average GFLOPS (Built-in only): ", @sprintf("%.3f", gflops_builtin))
