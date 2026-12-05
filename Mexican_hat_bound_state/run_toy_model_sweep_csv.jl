include(joinpath(@__DIR__, "toy_model_channel_energies.jl"))

function print_usage_and_exit()
    println(
        """
        Usage:
          julia run_toy_model_sweep_csv.jl [--Eg VAL] [--k0 VAL] [--epsilon_prime VAL] [--dtimesk0 VAL]

        Notes:
          - Also accepts typo alias: --epsilon_rpime
          - d is computed as d = dtimesk0 / k0
          - k0 must be nonzero
        """,
    )
    exit(0)
end

function parse_cli_params(args::Vector{String})
    params = Dict{String, Float64}(
        "Eg" => 0.0,
        "k0" => 1.0,
        "epsilon_prime" => 1.0,
        "dtimesk0" => 1000.0,
    )

    i = 1
    while i <= length(args)
        arg = args[i]

        if arg in ("--help", "-h")
            print_usage_and_exit()
        end

        if !startswith(arg, "--")
            error("Unrecognized argument format: $arg. Use --key value or --key=value.")
        end

        key = ""
        val_str = ""
        if occursin("=", arg)
            kv = split(arg[3:end], "=", limit = 2)
            key = kv[1]
            val_str = kv[2]
        else
            key = arg[3:end]
            i += 1
            i > length(args) && error("Missing value for argument --$key")
            val_str = args[i]
        end

        if !haskey(params, key)
            error("Unknown argument --$key. Use --help for valid options.")
        end

        params[key] = parse(Float64, val_str)
        i += 1
    end

    return params
end

# Sweep settings requested by user.
b_values = range(0,6,30)
V0_values = range(0.01,60,40)
params = parse_cli_params(ARGS)
Eg = params["Eg"]
k0 = params["k0"]
epsilon_prime = params["epsilon_prime"]
dtimesk0 = params["dtimesk0"];


if iszero(k0)
    error(
        "k0 = 0.0 makes this model singular (division by k0 and d = 1000/k0). " *
        "Please set k0 to a nonzero value before running the sweep.",
    )
end


d = dtimesk0 / k0

token(x) = replace(replace(string(x), "." => "p"), "-" => "m")
output_csv = joinpath(
    @__DIR__,
    "toy_model_channel_energies_sweep_dtk$(token(dtimesk0))_Eg$(token(Eg)).csv",
)

println("Running sweep with parameters:")
println("  Eg = $Eg")
println("  k0 = $k0")
println("  epsilon_prime = $epsilon_prime")
println("  dtimesk0 = $dtimesk0")
println("  d = $d")
println("  output_csv = $output_csv")

header = [
    "b",
    "V0",
    "dtimesk0",
    "Eg",
    "k0",
    "d",
    "epsilon_prime",
    "E_l_-5",
    "E_l_-4",
    "E_l_-3",
    "E_l_-2",
    "E_l_-1",
    "E_l_0",
    "E_l_1",
    "E_l_2",
    "E_l_3",
    "E_l_4",
    "E_l_5",
]

open(output_csv, "w") do io
    println(io, join(header, ","))
    flush(io)

    total = length(b_values) * length(V0_values)
    idx = 0

    for b in b_values
        for V0 in V0_values
            idx += 1
            println("[$idx/$total] b=$b, V0=$V0")

            energies = eleven_channel_energies(
                Float64(b),
                Eg,
                Float64(V0),
                k0,
                d,
                epsilon_prime,
            )

            row = vcat(
                string(b),
                string(V0),
                string(dtimesk0),
                string(Eg),
                string(k0),
                string(d),
                string(epsilon_prime),
                string.(energies),
            )
            println(io, join(row, ","))
            flush(io)
        end
    end
end

println("Saved: $output_csv")
