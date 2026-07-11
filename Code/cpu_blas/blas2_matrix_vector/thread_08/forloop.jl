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
times_forloop = Float64[]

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

println("\nRun | For-loop Time (s)")
println("----------------------")

last_A = nothing
last_x = nothing

for i in 1:10
    A = rand(1.0:0.01:10.0, rows, cols_and_vec)
    x = rand(1.0:0.01:10.0, cols_and_vec)

    bench = @benchmark matvec_forloop($A, $x)
    time_sec = minimum(bench.times) / 1e9

    push!(times_forloop, time_sec)
    @printf("%3d | %24.15f\n", i, time_sec)

    global last_A = A
    global last_x = x
end

avg_time_forloop = mean(times_forloop)
gflops_forloop = (flops / avg_time_forloop) / 1e9

y_manual = matvec_forloop(last_A, last_x)
y_builtin = last_A * last_x

println("\nAverage For-loop Time: ", @sprintf("%.15f seconds", avg_time_forloop))
println("Average GFLOPS (For-loop only): ", @sprintf("%.3f", gflops_forloop))
println("Are manual for-loop and built-in results approximately equal? ", isapprox(y_manual, y_builtin))
println("Number of Threads: ", Base.Threads.nthreads())  # <--- added this line
