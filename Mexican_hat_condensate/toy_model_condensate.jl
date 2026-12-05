using LinearAlgebra

"""
    compute_toy_model_condensate_channel_eigenvalues(b, Eg, V0, temp, k0, d, epsilon_prime;
        nn=101, nTheta_bulk=120, nTheta_diag=600, diag_k_band_factor=3.0,
        l_values=-5:5, q_epsilon=nothing)

Compute the largest eigenvalue in each angular-momentum channel `l` for the
linearized condensate toy-model kernel from
`test_toy_model_Landau_level_condensate.ipynb`.

Returns a named tuple:
`(l_values = Vector{Int}, eigenvalues = Vector{Float64}, best_l = Int, best_eigenvalue = Float64)`.
"""
function compute_toy_model_condensate_channel_eigenvalues(
    b,
    Eg,
    V0,
    temp,
    k0,
    d,
    epsilon_prime;
    nn::Int = 101,
    nTheta_bulk::Int = 120,
    nTheta_diag::Int = 600,
    diag_k_band_factor::Float64 = 3.0,
    l_values = -5:5,
    q_epsilon = nothing,
)
    if iszero(k0)
        error("k0 must be nonzero.")
    end
    if temp <= 0
        error("temp must be positive.")
    end

    k_array = range(0, 4 * k0, nn)
    dk = k_array[2] - k_array[1]
    one_over_L = dk / (2 * pi)
    diag_k_band = diag_k_band_factor * dk

    dtheta_bulk = 2 * pi / nTheta_bulk
    theta_bulk = range(dtheta_bulk / 2, step = dtheta_bulk, length = nTheta_bulk)
    wtheta_bulk = fill(dtheta_bulk / (2 * pi), nTheta_bulk)

    dtheta_diag = 2 * pi / nTheta_diag
    theta_diag = range(dtheta_diag / 2, step = dtheta_diag, length = nTheta_diag)
    wtheta_diag = fill(dtheta_diag / (2 * pi), nTheta_diag)

    local_q_epsilon =
        q_epsilon === nothing ? 1e-3 / max((d * k0)^2, eps()) : Float64(q_epsilon)

    function Lambda(k1, theta1, k2, theta2)
        return exp(-0.5 * im * b * k1 * k2 * sin(theta1 - theta2)) *
               exp(
            -abs(b) * (
                (k1 * cos(theta1) - k2 * cos(theta2))^2 +
                (k1 * sin(theta1) - k2 * sin(theta2))^2
            ) / 4,
        )
    end

    function kinetic_energy_conduction(k)
        return 0.5 * (epsilon_prime * (k^2 - k0^2)^2 / k0^4 + Eg)
    end

    function kinetic_energy_valence(k)
        return -0.5 * (epsilon_prime * (k^2 - k0^2)^2 / k0^4 + Eg)
    end

    function V_q_original(q)
        q_prime = sqrt(q^2 + local_q_epsilon * k0^2)
        return V0 * tanh(q_prime * d) / (k0 * q_prime)
    end

    function V_l_A(k, p, l_ang)
        theta = abs(k - p) <= diag_k_band ? theta_diag : theta_bulk
        wtheta = abs(k - p) <= diag_k_band ? wtheta_diag : wtheta_bulk

        result = 0 * im
        @inbounds for ii in eachindex(theta)
            th = theta[ii]
            lambda_k1_k2 = Lambda(k, 0, p, th)
            q = sqrt(k^2 + p^2 - 2 * k * p * cos(th))
            result += wtheta[ii] * exp(im * l_ang * th) * V_q_original(q) * lambda_k1_k2^2
        end
        return result
    end

    # Notebook factor: sqrt(k * tanh((Ec-Ev)/(4T)) / (Ec-Ev)).
    F_array = Vector{Float64}(undef, nn)
    @inbounds for ii in 1:nn
        k = k_array[ii]
        delta = kinetic_energy_conduction(k) - kinetic_energy_valence(k)
        F_array[ii] = sqrt(k * tanh(delta / (4 * temp)) / delta)
    end

    function M_l_matrix(l_val)
        M = Matrix{ComplexF64}(undef, nn, nn)
        @inbounds for ii in 1:nn
            for jj in 1:nn
                M[ii, jj] = one_over_L * V_l_A(k_array[ii], k_array[jj], l_val) * F_array[ii] * F_array[jj]
            end
        end
        return M
    end

    channels = collect(l_values)
    eigenvalues = Vector{Float64}(undef, length(channels))

    for (idx, l_val) in enumerate(channels)
        M = M_l_matrix(l_val)
        Mh = Hermitian((M + adjoint(M)) / 2)
        eigenvalues[idx] = real(eigen(Mh).values[end])
    end

    best_eigenvalue, best_idx = findmax(eigenvalues)
    best_l = channels[best_idx]

    return (
        l_values = channels,
        eigenvalues = eigenvalues,
        best_l = best_l,
        best_eigenvalue = best_eigenvalue,
    )
end

"""
    eleven_channel_condensate_eigenvalues(b, Eg, V0, temp, k0, d, epsilon_prime; kwargs...)

Convenience wrapper that returns eigenvalues for l = -5:5 in that order.
"""
function eleven_channel_condensate_eigenvalues(b, Eg, V0, temp, k0, d, epsilon_prime; kwargs...)
    result = compute_toy_model_condensate_channel_eigenvalues(
        b,
        Eg,
        V0,
        temp,
        k0,
        d,
        epsilon_prime;
        l_values = -5:5,
        kwargs...,
    )
    return result.eigenvalues
end
