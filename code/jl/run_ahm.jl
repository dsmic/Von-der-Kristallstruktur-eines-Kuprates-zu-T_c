# DQMC for the 2D attractive Hubbard model with SmoQyDQMC.jl
#
#   H = -t sum_<ij>,s (c+_is c_js + h.c.) + U sum_i (n_iu - 1/2)(n_id - 1/2) - mu sum_i n_i,   U <= 0
#
# Hubbard-Stratonovich decoupling in the density channel (HubbardDensityHirschHST):
# real for U <= 0, so no sign problem.
#
# Usage:
#   julia --project=code/jl code/jl/run_ahm.jl U mu Lx Ly beta dtau N_therm N_meas N_bins sID outdir [n_target]
#   If n_target is given, mu is tuned by MuTuner after every sweep (thermalisation and
#   measurement, as in SmoQy's density-tuning tutorial); mu is then the initial guess.
#
# Measurements (all from SmoQy's process_measurements, exported as CSV):
#   global: density, double occupancy, kinetic energy, sign
#   integrated: current (hopping id 1 = +x bond, i.e. Lambda_xx(q, iw=0)),
#               pair (on-site s-wave), spin_z, density
#   equal-time: pair, density, spin_z

using SmoQyDQMC
import SmoQyDQMC.LatticeUtilities as lu
import SmoQyDQMC.JDQMCFramework as dqmcf
import SmoQyDQMC.MuTuner as mt
using Random
using Printf

function run_simulation(; sID, U, μ, Lx, Ly, β, Δτ, N_therm, N_measurements, N_bins,
                        N_updates = 1, n_stab = 10, δG_max = 1e-6,
                        seed = abs(rand(Int)), filepath = ".", n_target = NaN)

    tune = !isnan(n_target)
    prefix = tune ? (@sprintf "ahm_U%.2f_n%.3f_L%dx%d_b%.3f_dt%.3f" U n_target Lx Ly β Δτ) :
                    (@sprintf "ahm_U%.2f_mu%.3f_L%dx%d_b%.3f_dt%.3f" U μ Lx Ly β Δτ)
    simulation_info = SimulationInfo(filepath = filepath, datafolder_prefix = prefix,
                                     write_bins_concurrent = false, sID = sID)
    initialize_datafolder(simulation_info)
    rng = Xoshiro(seed)

    metadata = Dict{String,Any}()
    metadata["N_therm"] = N_therm; metadata["N_measurements"] = N_measurements
    metadata["N_updates"] = N_updates; metadata["N_bins"] = N_bins
    metadata["n_stab_init"] = n_stab; metadata["dG_max"] = δG_max; metadata["seed"] = seed
    metadata["local_acceptance_rate"] = 0.0; metadata["reflection_acceptance_rate"] = 0.0
    metadata["n_target"] = n_target; metadata["mu_init"] = μ

    unit_cell = lu.UnitCell(lattice_vecs = [[1.0, 0.0], [0.0, 1.0]], basis_vecs = [[0.0, 0.0]])
    lattice = lu.Lattice(L = [Lx, Ly], periodic = [true, true])
    model_geometry = ModelGeometry(unit_cell, lattice)

    bond_px = lu.Bond(orbitals = (1,1), displacement = [1, 0])
    bond_px_id = add_bond!(model_geometry, bond_px)
    bond_py = lu.Bond(orbitals = (1,1), displacement = [0, 1])
    bond_py_id = add_bond!(model_geometry, bond_py)

    t = 1.0
    tight_binding_model = TightBindingModel(
        model_geometry = model_geometry,
        t_bonds = [bond_px, bond_py],   # hopping id 1 = x, 2 = y
        t_mean = [t, t], t_std = [0., 0.],
        ϵ_mean = [0.], ϵ_std = [0.], μ = μ)

    hubbard_model = HubbardModel(ph_sym_form = true, U_orbital = [1], U_mean = [U], U_std = [0.])

    model_summary(simulation_info = simulation_info, β = β, Δτ = Δτ,
                  model_geometry = model_geometry, tight_binding_model = tight_binding_model,
                  interactions = (hubbard_model,))

    tight_binding_parameters = TightBindingParameters(
        tight_binding_model = tight_binding_model, model_geometry = model_geometry, rng = rng)
    hubbard_parameters = HubbardParameters(
        model_geometry = model_geometry, hubbard_model = hubbard_model, rng = rng)
    hst_parameters = HubbardDensityHirschHST(
        β = β, Δτ = Δτ, hubbard_parameters = hubbard_parameters, rng = rng)
    μtuner = tune ? mt.init_mutunerlogger(target_density = n_target, inverse_temperature = β,
        system_size = lu.nsites(unit_cell, lattice), initial_chemical_potential = μ,
        complex_sign_problem = false) : nothing

    mc = initialize_measurement_container(model_geometry, β, Δτ)
    initialize_measurements!(mc, tight_binding_model)
    initialize_measurements!(mc, hubbard_model)
    for corr in ("density", "pair", "spin_z")
        initialize_correlation_measurements!(measurement_container = mc, model_geometry = model_geometry,
            correlation = corr, time_displaced = false, integrated = true, pairs = [(1, 1)])
    end
    initialize_correlation_measurements!(measurement_container = mc, model_geometry = model_geometry,
        correlation = "current", time_displaced = false, integrated = true,
        pairs = [(1, 1), (2, 2)])

    fpi_up = FermionPathIntegral(tight_binding_parameters = tight_binding_parameters, β = β, Δτ = Δτ)
    fpi_dn = FermionPathIntegral(tight_binding_parameters = tight_binding_parameters, β = β, Δτ = Δτ)
    initialize!(fpi_up, fpi_dn, hubbard_parameters)
    initialize!(fpi_up, fpi_dn, hst_parameters)
    Bup = initialize_propagators(fpi_up, symmetric = false, checkerboard = false)
    Bdn = initialize_propagators(fpi_dn, symmetric = false, checkerboard = false)
    fgc_up = dqmcf.FermionGreensCalculator(Bup, β, Δτ, n_stab)
    fgc_dn = dqmcf.FermionGreensCalculator(Bdn, β, Δτ, n_stab)
    fgc_up_alt = dqmcf.FermionGreensCalculator(fgc_up)
    fgc_dn_alt = dqmcf.FermionGreensCalculator(fgc_dn)

    Gup = zeros(eltype(Bup[1]), size(Bup[1])); Gdn = zeros(eltype(Bdn[1]), size(Bdn[1]))
    logdetGup, sgndetGup = dqmcf.calculate_equaltime_greens!(Gup, fgc_up)
    logdetGdn, sgndetGdn = dqmcf.calculate_equaltime_greens!(Gdn, fgc_dn)
    Gup_ττ = similar(Gup); Gup_τ0 = similar(Gup); Gup_0τ = similar(Gup)
    Gdn_ττ = similar(Gdn); Gdn_τ0 = similar(Gdn); Gdn_0τ = similar(Gdn)
    δG = zero(logdetGup); δθ = zero(logdetGup)

    function sweep!()
        (acc, logdetGup, sgndetGup, logdetGdn, sgndetGdn) = reflection_update!(
            Gup, logdetGup, sgndetGup, Gdn, logdetGdn, sgndetGdn, hst_parameters,
            fermion_path_integral_up = fpi_up, fermion_path_integral_dn = fpi_dn,
            fermion_greens_calculator_up = fgc_up, fermion_greens_calculator_dn = fgc_dn,
            fermion_greens_calculator_up_alt = fgc_up_alt, fermion_greens_calculator_dn_alt = fgc_dn_alt,
            Bup = Bup, Bdn = Bdn, rng = rng)
        metadata["reflection_acceptance_rate"] += acc
        (ar, logdetGup, sgndetGup, logdetGdn, sgndetGdn, δG, δθ) = local_updates!(
            Gup, logdetGup, sgndetGup, Gdn, logdetGdn, sgndetGdn, hst_parameters,
            fermion_path_integral_up = fpi_up, fermion_path_integral_dn = fpi_dn,
            fermion_greens_calculator_up = fgc_up, fermion_greens_calculator_dn = fgc_dn,
            Bup = Bup, Bdn = Bdn, δG_max = δG_max, δG = δG, δθ = δθ, rng = rng,
            update_stabilization_frequency = true)   # since 2026-11-20 (stage 2/2b ran with false)
        metadata["local_acceptance_rate"] += ar
        if tune
            (logdetGup, sgndetGup, logdetGdn, sgndetGdn) = update_chemical_potential!(
                Gup, logdetGup, sgndetGup, Gdn, logdetGdn, sgndetGdn;
                chemical_potential_tuner = μtuner, tight_binding_parameters = tight_binding_parameters,
                fermion_path_integral_up = fpi_up, fermion_path_integral_dn = fpi_dn,
                fermion_greens_calculator_up = fgc_up, fermion_greens_calculator_dn = fgc_dn,
                Bup = Bup, Bdn = Bdn)
        end
        return nothing
    end

    t0 = time()
    for n in 1:N_therm
        sweep!()
        n % 100 == 0 && (println("therm ", n, "/", N_therm, "  t=", round(time() - t0, digits = 0), " s"); flush(stdout))
    end
    bin_size = N_measurements ÷ N_bins
    for m in 1:N_measurements
        for u in 1:N_updates
            sweep!()
        end
        (logdetGup, sgndetGup, logdetGdn, sgndetGdn, δG, δθ) = make_measurements!(
            mc, logdetGup, sgndetGup, Gup, Gup_ττ, Gup_τ0, Gup_0τ,
            logdetGdn, sgndetGdn, Gdn, Gdn_ττ, Gdn_τ0, Gdn_0τ,
            fermion_path_integral_up = fpi_up, fermion_path_integral_dn = fpi_dn,
            fermion_greens_calculator_up = fgc_up, fermion_greens_calculator_dn = fgc_dn,
            Bup = Bup, Bdn = Bdn, δG_max = δG_max, δG = δG, δθ = δθ,
            model_geometry = model_geometry, tight_binding_parameters = tight_binding_parameters,
            coupling_parameters = (hubbard_parameters, hst_parameters))
        write_measurements!(measurement_container = mc, simulation_info = simulation_info,
            model_geometry = model_geometry, measurement = m, bin_size = bin_size, Δτ = Δτ)
        m % bin_size == 0 && (println("meas ", m, "/", N_measurements, "  t=", round(time() - t0, digits = 0), " s"); flush(stdout))
    end
    merge_bins(simulation_info)
    nsw = N_therm + N_measurements * N_updates
    metadata["local_acceptance_rate"] /= nsw
    metadata["reflection_acceptance_rate"] /= nsw
    metadata["n_stab_final"] = fgc_up.n_stab
    metadata["dG"] = δG
    metadata["wall_seconds"] = time() - t0
    if tune
        metadata["mu_final"] = tight_binding_parameters.μ
        save_density_tuning_profile(simulation_info, μtuner, export_to_h5 = false, export_to_csv = true)
    end
    save_simulation_info(simulation_info, metadata)
    process_measurements(datafolder = simulation_info.datafolder, n_bins = N_bins,
                         export_to_csv = true, scientific_notation = true, decimals = 9, delimiter = " ")
    println("done: ", simulation_info.datafolder, "  wall=", round(time() - t0, digits = 1), " s")
    return simulation_info.datafolder
end

if abspath(PROGRAM_FILE) == @__FILE__
    a = ARGS
    run_simulation(U = parse(Float64, a[1]), μ = parse(Float64, a[2]),
                   Lx = parse(Int, a[3]), Ly = parse(Int, a[4]),
                   β = parse(Float64, a[5]), Δτ = parse(Float64, a[6]),
                   N_therm = parse(Int, a[7]), N_measurements = parse(Int, a[8]),
                   N_bins = parse(Int, a[9]), sID = parse(Int, a[10]), filepath = a[11],
                   n_target = length(a) >= 12 ? parse(Float64, a[12]) : NaN)
end
