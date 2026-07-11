using Random
using Statistics
using Printf
using BenchmarkTools
using LinearAlgebra  # for built-in dot()

print("Enter the size of the vectors: ")
n = parse(Int, readline())

flops = 2.0 * n
times = Float64[]

println("\nRun | Time (s)")
println("--------------")

function dot_forloop(x, y)
    s = 0.0
    @inbounds for i in 1:length(x)
        s += x[i] * y[i]
    end
    return s
end

# Initialize variables to store last inputs for approx check
last_x = nothing
last_y = nothing

for i in 1:10
    x = rand(1.0:0.01:10.0, n)
    y = rand(1.0:0.01:10.0, n)

    bench = @benchmark dot_forloop($x, $y)
    time_sec = minimum(bench.times) / 1e9

    push!(times, time_sec)
    @printf("%3d | %24.15f\n", i, time_sec)

    global last_x = x
    global last_y = y
end

avg_time = mean(times)
gflops = (flops / avg_time) / 1e9

# Compute results for approx check on last inputs
res_forloop = dot_forloop(last_x, last_y)
res_builtin = dot(last_x, last_y)

approx_result = isapprox(res_forloop, res_builtin; atol=1e-15, rtol=1e-15) ? "yes" : "no"

println("\nAverage Time: ", @sprintf("%.15f seconds", avg_time))
println("Average GFLOPS: ", @sprintf("%.3f", gflops))
println("Are manual for-loop and built-in results approximately equal? ", approx_result)
println("Number of Threads: ", Base.Threads.nthreads())  # Corrected line
