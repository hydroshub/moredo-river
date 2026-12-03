import math
import torch
import torch.nn as nn
import config  # External configuration



PHYS_STATES = ["S_SNOW", "S_MELTWATER", "S_AVAI", "S_FAST", "S_SLOW"]   # storages of the land model (mm)


# MLP: static attributes → parameter (time-invariant)
class StaticParamGenerator(nn.Module):
    def __init__(self, input_dim, output_keys, hidden_dim=16, dropout=0.3):
        super().__init__()
        self.output_keys = output_keys
        self.network = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, len(output_keys))
        )

    def forward(self, static_input):
        raw_out = self.network(static_input)
        return dict(zip(self.output_keys, torch.split(raw_out, 1, dim=-1)))


# MLP: (physical states_t / 100, static attributes) → parameter (updates each timestep)
class DynamicPhysicalParamGenerator(nn.Module):
    def __init__(self, n_states, n_attrs, output_keys, hidden_dim=32, dropout=0.3):
        super().__init__()
        self.output_keys = output_keys
        self.network = nn.Sequential(
            nn.Linear(n_states + n_attrs, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, len(output_keys))
        )

    def forward(self, states_scaled, attr_input):
        x = torch.cat([states_scaled, attr_input], dim=-1)
        raw_out = self.network(x)
        return dict(zip(self.output_keys, torch.split(raw_out, 1, dim=-1)))


# LSTMCell: sequential (drivers_t, static attributes) → hidden → parameter
class DynamicLSTMParamGenerator(nn.Module):
    def __init__(self, n_drivers, n_attrs, hidden_size, output_keys, dropout=0.3):
        super().__init__()
        self.hidden_size = hidden_size
        self.output_keys = output_keys
        self.lstm_cell = nn.LSTMCell(n_drivers + n_attrs, hidden_size)
        self.dropout   = nn.Dropout(dropout)
        self.head      = nn.Linear(hidden_size, len(output_keys))

    def forward(self, driver_input, attr_input, h, c):
        x = torch.cat([driver_input, attr_input], dim=-1)
        h, c = self.lstm_cell(x, (h, c))
        raw_out = self.head(self.dropout(h))
        return dict(zip(self.output_keys, torch.split(raw_out, 1, dim=-1))), h, c


class HydroProcess(nn.Module):
    def __init__(self):
        super().__init__()

    def rainsnow_partition(self, drivers, params, states, fluxes, diagnos):
        # Partition precipitation into snow and rain based on temperature
        t, p = drivers['T'], drivers['P']
        tsnow = params['snow_tsnow']
        train = params['snow_train']

        snow_frac = torch.where(t <= tsnow, 1.0,
                                torch.where(t >= train, 0.0,
                                            (train - t) / (train - tsnow)))

        fluxes['snow'] = p * snow_frac
        fluxes['rain'] = p - fluxes['snow']
        return drivers, params, states, fluxes, diagnos

    def snow_bucket(self, drivers, params, states, fluxes, diagnos):
        # Snow pack: frozen water S_SNOW and liquid water held in the pack S_MELTWATER
        t     = drivers['T']
        fmt   = params['snow_fmt']
        tmelt = params['snow_tmelt']
        cfr   = params['snow_cfr']
        cwh   = params['snow_cwh']

        # Add snowfall to the frozen pack
        s_snow = states['S_SNOW'] + fluxes['snow']

        # Melt: frozen -> liquid, limited by the frozen pack
        melt   = torch.min(s_snow, fmt * torch.clamp(t - tmelt, min=0.0))
        s_snow = s_snow - melt
        s_mw   = states['S_MELTWATER'] + melt

        # Refreezing: liquid -> frozen, limited by the liquid store
        refreeze = torch.min(s_mw, cfr * fmt * torch.clamp(tmelt - t, min=0.0))
        s_snow   = s_snow + refreeze
        s_mw     = s_mw - refreeze

        # Release of liquid water exceeding the holding capacity (cwh × frozen pack)
        snow_out = torch.clamp(s_mw - cwh * s_snow, min=0.0)
        s_mw     = s_mw - snow_out

        fluxes['melt']        = melt
        fluxes['refreeze']    = refreeze
        fluxes['snow_out']    = snow_out
        states['S_SNOW']      = s_snow
        states['S_MELTWATER'] = s_mw
        return drivers, params, states, fluxes, diagnos

    def partition_available_water(self, drivers, params, states, fluxes, diagnos):
        # Partition water into:
        # - to_avai: fraction available to ecosystem functioning
        # - to_unavai: remainder bypassing to runoff
        total = fluxes['rain'] + fluxes['snow_out']                    # rain + liquid water released by the snowpack
        fluxes['to_avai'] = total * params['split_avai']
        fluxes['to_unavai'] = total * params['split_unavai']
        return drivers, params, states, fluxes, diagnos

    def _priestley_taylor_pet(self, T_C, Rn, patm):
        """Priestley-Taylor PET (mm/day). T_C in °C, Rn in W/m², patm in Pa."""
        Rn       = torch.clamp(Rn, min=0.0)
        lambda_v = (2501.0 - 2.361 * T_C) * 1e3
        e_sat    = 0.6108 * torch.exp(17.27 * T_C / (T_C + 237.3))
        delta    = torch.clamp(4098.0 * e_sat / ((T_C + 237.3) ** 2), min=0.0)
        gamma    = 1013.0 * patm / (622.0 * lambda_v)
        pet      = 1.26 * delta * Rn / (delta + gamma + 1e-6) / lambda_v * 86400.0
        return torch.clamp(pet, min=0.0)

    def _penman_monteith_pet(self, T_C, Rn, patm, vpd, u2):
        """FAO-56 Penman–Monteith reference ET (mm/day), G = 0. T_C in °C, Rn in W/m², patm in Pa,
        vpd in kPa, u2 (wind at 2 m) in m/s. Rn is not clipped: the aerodynamic term keeps PET > 0 in winter."""
        e_sat = 0.6108 * torch.exp(17.27 * T_C / (T_C + 237.3))
        delta = 4098.0 * e_sat / ((T_C + 237.3) ** 2)
        gamma = 0.000665 * patm / 1000.0
        pet   = (0.408 * delta * Rn * 0.0864 + gamma * 900.0 / (T_C + 273.0) * u2 * vpd) / (delta + gamma * (1.0 + 0.34 * u2))
        return torch.clamp(pet, min=0.0)

    def avai_bucket(self, drivers, params, states, fluxes, diagnos):
        # Update ecosystem-available soil water bucket
        s_tmp = states['S_AVAI'] + fluxes['to_avai']

        # Potential ET of the day (PET_METHOD)
        if config.PET_METHOD == "pm":
            diagnos['pet'] = self._penman_monteith_pet(drivers['T'], drivers['RAD'], params['patm'], drivers['VPD'], drivers['WIND'])
        else:
            diagnos['pet'] = self._priestley_taylor_pet(drivers['T'], drivers['RAD'], params['patm'])

        # Relative soil moisture (0–1) using fixed capacity threshold
        relmoist = torch.clamp(s_tmp / (params['avai_cap'] + 1e-6), 0.0, 1.0)
        ratio     = torch.clamp(relmoist / (params['avai_wetpoint'] + 1e-6), min=1e-3, max=1.0)
        f_wetness = torch.where(ratio >= 1.0, torch.ones_like(ratio), ratio ** params['avai_stress_exp'])

        # ET demand = PET · water stress · phenology
        f_phenology = params['avai_fphen']
        et_demand = diagnos['pet'] * f_wetness * f_phenology
        diagnos['f_phenology'] = f_phenology

        # Actual ET limited by the available water
        fluxes['et'] = torch.minimum(et_demand, s_tmp)

        # Water above the capacity overflows to the fast bucket
        s_tmp = s_tmp - fluxes['et']
        fluxes['overflow'] = torch.clamp(s_tmp - params['avai_cap'], min=0.0)

        # Update state
        states['S_AVAI'] = torch.clamp(s_tmp - fluxes['overflow'], min=0.0)

        diagnos['rel_moist']   = torch.clamp(states['S_AVAI'] / (params['avai_cap'] + 1e-6), 0.0, 1.0)
        diagnos['f_wetness']   = f_wetness
        return drivers, params, states, fluxes, diagnos

    def fast_bucket(self, drivers, params, states, fluxes, diagnos):
        # Simulate fast flow bucket
        s_tmp = states['S_FAST'] + fluxes['to_unavai'] + fluxes['overflow']

        # Percolation to slower bucket
        fluxes['perc'] = torch.minimum(params['fast_perc'], s_tmp)
        s_tmp = s_tmp - fluxes['perc']

        # Fast flow Q0: storage above theta_uzl drains at rate fast_k0
        q0 = params['fast_k0'] * torch.clamp(s_tmp - params['theta_uzl'], min=0.0)
        fluxes['q0'] = torch.clamp(q0, max=s_tmp)
        s_tmp = s_tmp - fluxes['q0']

        # Normal flow response
        q_fast = params['fast_kf'] * s_tmp
        fluxes['q_fast'] = torch.clamp(q_fast, max=s_tmp)

        # Update fast bucket storage
        states['S_FAST'] = torch.clamp(s_tmp - fluxes['q_fast'], min=0.0)
        return drivers, params, states, fluxes, diagnos

    def slow_bucket(self, drivers, params, states, fluxes, diagnos):
        # Simulate slow flow bucket (e.g., groundwater or baseflow reservoir)
        s_tmp = states['S_SLOW'] + fluxes['perc']

        # Outflow from slow reservoir
        q_slow = params['slow_ks'] * s_tmp
        fluxes['q_slow'] = torch.clamp(q_slow, max=s_tmp)

        # Update slow bucket storage
        states['S_SLOW'] = s_tmp - fluxes['q_slow']
        return drivers, params, states, fluxes, diagnos
    
    def river_bucket(self, drivers, params, states, fluxes, diagnos):
        # Total runoff: sum of q0 and normal and slow flow
        fluxes['q_total'] = fluxes['q0'] + fluxes['q_fast'] + fluxes['q_slow']
        return drivers, params, states, fluxes, diagnos


class RiverRouting(nn.Module):
    """River routing with one river store (m³) per cell; whole network in one batch.
    scheme: "lr" linear reservoir (river_lag_days) or "kw" kinematic wave (Manning, river_manning)."""
    SCHEMES   = ("lr", "kw")
    MIN_SLOPE = 1e-5   # floor of the bed slope

    def __init__(self, geometry, n_substeps, scheme="lr", checkpoint=False, compile=False):
        super().__init__()
        if scheme not in self.SCHEMES:
            raise ValueError(f"Unknown ROUTING_SCHEME: '{scheme}'. Expected one of {self.SCHEMES}.")
        self.n_substeps = n_substeps
        self.scheme     = scheme
        self.checkpoint = checkpoint   # recompute sub-steps in backward
        # Optionally compile the sub-step
        if compile:
            import torch._dynamo as dynamo
            dynamo.config.cache_size_limit = max(dynamo.config.cache_size_limit, 32)
        self._substep = torch.compile(self.substep, dynamic=False) if compile else self.substep
        area          = geometry['cell_area_m2']
        upstream_area = torch.as_tensor(geometry['upstream_area_m2'], dtype=area.dtype)
        # Non-persistent: follows model.to(device), stays out of the state_dict
        self.register_buffer('downstream_idx',   geometry['downstream_idx'].clone(),               persistent=False)
        self.register_buffer('interior',         (~geometry['sink_mask'])[:, None].to(area.dtype), persistent=False)
        self.register_buffer('cell_area_m2',     area[:, None].clone(),                            persistent=False)
        self.register_buffer('upstream_area_m2', upstream_area[:, None],                           persistent=False)

        if scheme == "kw":
            column = lambda k: torch.as_tensor(geometry[k], dtype=area.dtype)[:, None].clone()
            self.register_buffer('river_length_m', column('river_length_m'), persistent=False)
            self.register_buffer('river_width_m',  column('river_width_m'),  persistent=False)
            # Bed slope to the downstream cell
            drop = column('catchment_elevation_m') - column('downstream_elevation_m')
            self.register_buffer('bed_slope', torch.clamp(drop / column('downstream_distance_m'), min=self.MIN_SLOPE),
                                 persistent=False)

    @property
    def n_cells(self):
        return self.cell_area_m2.shape[0]

    def init_states(self, batch_size, device):
        if batch_size != self.n_cells:
            raise ValueError(f"Routing needs the complete river network in one batch: "
                             f"got {batch_size} cells, network has {self.n_cells}")
        return {'river_storage_m3': torch.zeros(batch_size, 1, device=device)}

    def storage_mm(self, states):
        return states['river_storage_m3'] * 1000.0 / self.cell_area_m2

    def channel_depth(self, storage):
        return storage / (self.river_length_m * self.river_width_m)

    def manning_flow(self, depth, slope, manning):
        """Manning discharge (m³/s) of a rectangular channel."""
        radius = torch.clamp(self.river_width_m * depth / (self.river_width_m + 2.0 * depth), min=1e-6)
        return self.river_width_m * depth * radius ** (2.0 / 3.0) * torch.sqrt(slope) / manning

    def substep(self, storage, local_in, release, manning):
        """One sub-step → (storage, outflow volume)."""
        if self.scheme == "lr":
            out = storage * release
        else:
            # Channel outflow limited to the water in the channel
            dt  = 86400.0 / self.n_substeps
            out = torch.minimum(self.manning_flow(self.channel_depth(storage), self.bed_slope, manning) * dt, storage)
        upstream_in = torch.zeros_like(storage).index_add(0, self.downstream_idx, out * self.interior)
        return storage - out + upstream_in + local_in, out

    def route_day(self, storage, local_in, release, manning):
        """One day of sub-steps → (storage, released volume)."""
        released = torch.zeros_like(storage)
        for _ in range(self.n_substeps):
            storage, out = self._substep(storage, local_in, release, manning)
            released = released + out
        return storage, released

    def step(self, params, states, fluxes, diagnos):
        # Route local runoff downstream
        dt       = 86400.0 / self.n_substeps
        local_in = fluxes['q_total'] * self.cell_area_m2 / 1000.0 / self.n_substeps   # m³ per sub-step
        release  = dt / (params['river_lag_days'] * 86400.0 + dt) if self.scheme == "lr" else None
        args = (states['river_storage_m3'], local_in, release, params.get('river_manning'))
        if self.checkpoint and torch.is_grad_enabled():
            from torch.utils.checkpoint import checkpoint
            storage, released = checkpoint(self.route_day, *args, use_reentrant=False, preserve_rng_state=False)
        else:
            storage, released = self.route_day(*args)

        states['river_storage_m3'] = storage
        if self.scheme == "kw":
            diagnos['river_depth_m'] = self.channel_depth(storage)
        fluxes['q_routed']    = released / 86400.0                          # m³/s
        fluxes['q_routed_mm'] = released * 1000.0 / self.upstream_area_m2   # mm/day over the upstream area
        return states, fluxes, diagnos


class HybridModel(nn.Module):
    def __init__(self, param_config, nn_attr_cols, passthrough_cols, input_cols,
                 lstm_hidden_size, geometry):
        super().__init__()

        self.param_config     = param_config
        self.nn_attr_cols     = list(nn_attr_cols)
        self.passthrough_cols = list(passthrough_cols) if passthrough_cols else []
        self.lstm_hidden_size = lstm_hidden_size
        normed_attrs = [f"{c}_normed" for c in self.nn_attr_cols]
        raw_attrs    = [f"{c}_raw"    for c in self.passthrough_cols]
        self.all_cols = input_cols + normed_attrs + raw_attrs

        # LSTM drivers per dynamic_lstm_state parameter
        lstm_params = [p for p, (_, mode, _) in param_config.items() if mode == 'dynamic_lstm_state']
        missing = [p for p in lstm_params if p not in config.LSTM_DRIVERS]
        if missing:
            raise ValueError(f"LSTM_DRIVERS needs the drivers of the dynamic_lstm_state parameters {missing}")
        self.lstm_drivers = {p: list(config.LSTM_DRIVERS[p]) for p in lstm_params}
        self.lstm_driver_names = sorted(set().union(*self.lstm_drivers.values()))
        for p, names in self.lstm_drivers.items():
            if not set(names) <= set(config.DRIVER_NORM):
                raise ValueError(f"LSTM_DRIVERS['{p}']: each driver needs a normalisation in DRIVER_NORM {list(config.DRIVER_NORM)}")
            if "VPD" in names and config.PET_METHOD != "pm":
                raise ValueError(f"LSTM_DRIVERS['{p}'] uses VPD, which needs PET_METHOD 'pm'")
        n_phys_states = len(PHYS_STATES)

        self.param_generators = nn.ModuleDict()   # static
        self.param_dyn_phys   = nn.ModuleDict()   # dynamic_physical_state
        self.param_dyn_lstm   = nn.ModuleDict()   # dynamic_lstm_state
        self.param_constants  = nn.ParameterDict()

        dropout = getattr(config, "PARAM_DROPOUT", 0.3)

        for pname, (_, mode, attrs) in param_config.items():
            if mode == 'constant':
                self.param_constants[pname] = nn.Parameter(torch.zeros(1))
            elif mode == 'static':
                self.param_generators[pname] = StaticParamGenerator(len(attrs), [pname], dropout=dropout)
            elif mode == 'dynamic_physical_state':
                self.param_dyn_phys[pname] = DynamicPhysicalParamGenerator(
                    n_phys_states, len(attrs), [pname], dropout=dropout)
            elif mode == 'dynamic_lstm_state':
                self.param_dyn_lstm[pname] = DynamicLSTMParamGenerator(
                    len(self.lstm_drivers[pname]), len(attrs), lstm_hidden_size, [pname], dropout=dropout)

        # Initial parameter values (PARAM_INIT)
        for pname, value in getattr(config, "PARAM_INIT", {}).items():
            (low, high), mode, _ = param_config[pname]
            logit = math.log((value - low) / (high - value))
            if mode == 'constant':
                self.param_constants[pname].data.fill_(logit)
            elif mode == 'dynamic_lstm_state':
                self.param_dyn_lstm[pname].head.bias.data.fill_(logit)
            else:
                group = self.param_generators if mode == 'static' else self.param_dyn_phys
                group[pname].network[-1].bias.data.fill_(logit)

        if config.PET_METHOD not in ("pt", "pm"):
            raise ValueError(f"Unknown PET_METHOD: '{config.PET_METHOD}'. Expected 'pt' or 'pm'.")
        if config.PET_METHOD == "pm" and not {"VPD", "WIND"} <= set(config.DRIVER_COLS_MAP):
            raise ValueError("PET_METHOD 'pm' needs the VPD and WIND drivers in DRIVER_COLS_MAP")
        self.process = HydroProcess()

        # River routing on the river-network geometry
        scheme = getattr(config, "ROUTING_SCHEME", "kw")
        self.routing = RiverRouting(geometry, config.ROUTING_N_SUBSTEPS, scheme,
                                    checkpoint=getattr(config, "ROUTING_CHECKPOINT", False),
                                    compile=getattr(config, "ROUTING_COMPILE", False))
        routing_param = 'river_lag_days' if scheme == "lr" else 'river_manning'
        if routing_param not in param_config:
            raise ValueError(f"Routing scheme '{scheme}' needs '{routing_param}' in PARAM_CONFIG")

    
    def init_states(self, batch_size, device=None):
        if device is None:
            device = next(self.parameters()).device
        states = {k: torch.zeros(batch_size, 1, device=device) for k in PHYS_STATES}
        states.update(self.routing.init_states(batch_size, device))
        return states

    def init_diagnos(self, batch_size, device=None):
        if device is None:
            device = next(self.parameters()).device
        diagnos = {
            'rel_moist': torch.zeros(batch_size, 1, device=device),
        }
        return diagnos

    def init_hidden(self, batch_size, device=None):
        if device is None:
            device = next(self.parameters()).device
        hidden = {}
        for pname in self.param_dyn_lstm:
            h = torch.zeros(batch_size, self.lstm_hidden_size, device=device)
            c = torch.zeros(batch_size, self.lstm_hidden_size, device=device)
            hidden[pname] = (h, c)
        return hidden

    def static_param_raw(self, x_attrs):
        """Raw (pre-sigmoid) static parameters → {name: [B, 1]}."""
        return {pname: self.param_generators[pname](torch.cat([x_attrs[f"{c}_normed"] for c in attrs], dim=-1))[pname]
                for pname, (_, mode, attrs) in self.param_config.items() if mode == 'static'}

    @staticmethod
    def _attr_input(x_attrs, attrs, like):
        """Normed attributes of a dynamic parameter → [B, n_attrs] ([B, 0] if none)."""
        if not attrs:
            return like.new_zeros(like.shape[0], 0)
        return torch.cat([x_attrs[f"{c}_normed"] for c in attrs], dim=-1)

    def generate_params(self, x_attrs, drivers, states, diagnos, hidden, static_raw=None):
        B = next(iter(states.values())).shape[0]

        sn = config.STATE_NORM
        states_scaled = torch.cat([(states[k] - sn[k][0]) / sn[k][1] for k in PHYS_STATES], dim=-1)
        dn = config.DRIVER_NORM
        driver_scaled = {k: (drivers[k] - dn[k][0]) / dn[k][1] for k in self.lstm_driver_names}

        param_raw = {}
        for pname, (_, mode, attrs) in self.param_config.items():
            if mode == 'constant':
                param_raw[pname] = self.param_constants[pname].view(1, 1).expand(B, 1)
            elif mode == 'static':
                if static_raw is not None:
                    param_raw[pname] = static_raw[pname]
                else:
                    attr_input = torch.cat([x_attrs[f"{c}_normed"] for c in attrs], dim=-1)
                    param_raw[pname] = self.param_generators[pname](attr_input)[pname]
            elif mode == 'dynamic_physical_state':
                attr_input = self._attr_input(x_attrs, attrs, states_scaled)
                param_raw[pname] = self.param_dyn_phys[pname](states_scaled, attr_input)[pname]
            elif mode == 'dynamic_lstm_state':
                attr_input = self._attr_input(x_attrs, attrs, states_scaled)
                driver_input = torch.cat([driver_scaled[k] for k in self.lstm_drivers[pname]], dim=-1)
                h, c = hidden[pname]
                result, h, c = self.param_dyn_lstm[pname](driver_input, attr_input, h, c)
                param_raw[pname] = result[pname]
                hidden[pname] = (h, c)

        params = {}
        for k, ((low, high), _, __) in self.param_config.items():
            v_scaled = torch.sigmoid(param_raw[k]) * (high - low) + low
            params[k] = torch.clamp(v_scaled, min=low, max=high)

        if config.AVAI_CAP_MODE == "informed":
            lai_avg      = x_attrs[config.ATTR_COLS_MAP["LAI_AVG"] + "_raw"]   # raw passthrough
            slope_normed = x_attrs[config.ATTR_COLS_MAP["SLOPE"] + "_normed"] # normed NN input
            lai_scaled   = lai_avg / (lai_avg + 3)
            slope_scaled = 1 - (torch.sigmoid(slope_normed) - 0.5)
            params['avai_cap'] = params['avai_cap_base'] * lai_scaled * (1 + slope_scaled) + 50
        # "direct" mode: avai_cap is learned directly, nothing to do

        rel_moist  = torch.clamp(diagnos['rel_moist'], min=0.01, max=1.0)
        split_unavai = rel_moist ** params['split_k'] # fraction of the input that becomes runoff
        # Full bucket (S_AVAI at avai_cap): all incoming water bypasses to runoff
        split_unavai = torch.where(states['S_AVAI'] >= params['avai_cap'], torch.ones_like(split_unavai), split_unavai)
        params['split_unavai'] = split_unavai
        params['split_avai'] = 1.0 - params['split_unavai']

        # Atmospheric pressure from elevation (ele_mt_sav_raw is true elevation in metres)
        ele_m = torch.clamp(x_attrs["ele_mt_sav_raw"], min=0.0)
        params['patm'] = 101325.0 * ((1.0 - 0.0065 * ele_m / 288.15) ** 5.255)  # Pa

        return params
    

    def forward(self, x_seq, show_progress=False, states=None, diagnos=None, hidden=None, log_to_cpu=False):
        
        B, T, _ = x_seq.shape
        device = x_seq.device

        # Unpack flat tensor to named dict — no hardcoded indices beyond this point
        x = {col: x_seq[:, :, i:i+1] for i, col in enumerate(self.all_cols)}

        # ---- ----- ----
        # Initialize logs
        # ---- ----- ----
        all_fluxes, all_states, all_diagnos, all_params = {}, {}, {}, {}
    
        # ---- ----- ----
        # Initialize states
        # ---- ----- ----
        if states is None:
            states = self.init_states(B, device=device)
        if diagnos is None:
            diagnos = self.init_diagnos(B, device=device)
        if hidden is None:
            hidden = self.init_hidden(B, device=device)

        # ---- ----- ----
        # Drivers and static attributes
        # ---- ----- ----
        fm = config.DRIVER_COLS_MAP

        # Build attr lookup: normed (NN) + raw (passthrough, static → take t=0)
        x_attrs = {f"{c}_normed": x[f"{c}_normed"].mean(dim=1) for c in self.nn_attr_cols}
        for c in self.passthrough_cols:
            x_attrs[f"{c}_raw"] = x[f"{c}_raw"][:, 0, :]

        # Static parameters once per forward (per day with dropout in training)
        per_day_dropout = self.training and getattr(config, "PARAM_DROPOUT", 0.3) > 0
        static_raw = None if per_day_dropout else self.static_param_raw(x_attrs)

        # ---- ----- ----
        # Time loop
        # ---- ----- ----
        time_iter = range(T)

        if show_progress:
            from tqdm import tqdm
            import sys
            time_iter = tqdm(time_iter, desc="Forward", ncols=100, miniters=100, file=sys.stderr)

        # Loop over timesteps
        for t in time_iter:
            # ---- drivers inputs ----
            drivers = {
                'P':   x[fm["P"]][:, t, :].clamp(min=0.0),   # tiny negative P in the forcing would give negative storage
                'T':   x[fm["T"]][:, t, :],
                'RAD': x[fm["RAD_SW"]][:, t, :] + x[fm["RAD_LW"]][:, t, :],
                'LAI': x[fm["LAI"]][:, t, :],
            }
            if config.PET_METHOD == "pm":
                drivers['VPD']  = x[fm["VPD"]][:, t, :]
                drivers['WIND'] = x[fm["WIND"]][:, t, :]

            # ---- Generate parameters ----
            params = self.generate_params(x_attrs, drivers, states, diagnos, hidden, static_raw=static_raw)

            # ---- Run hydro process ----
            fluxes = {}
            for fn in [
                self.process.rainsnow_partition,
                self.process.snow_bucket,
                self.process.partition_available_water,
                self.process.avai_bucket,
                self.process.fast_bucket,
                self.process.slow_bucket,
                self.process.river_bucket,
            ]:
                drivers, params, states, fluxes, diagnos = fn(drivers, params, states, fluxes, diagnos)

            # ---- Route local runoff downstream ----
            states, fluxes, diagnos = self.routing.step(params, states, fluxes, diagnos)

            # ---- Update logs ----
            s_tws = sum(states[k] for k in PHYS_STATES) + self.routing.storage_mm(states)
            diagnos['S_TWS'] = s_tws

            for k, v in fluxes.items():
                v_log = v.cpu().detach() if log_to_cpu else v
                all_fluxes.setdefault(k, []).append(v_log.unsqueeze(1))

            for k, v in states.items():
                v_log = v.cpu().detach() if log_to_cpu else v
                all_states.setdefault(k, []).append(v_log.unsqueeze(1))

            for k, v in params.items():
                v_log = v.cpu().detach() if log_to_cpu else v
                all_params.setdefault(k, []).append(v_log.unsqueeze(1))

            for k, v in diagnos.items():
                v_log = v.cpu().detach() if log_to_cpu else v
                all_diagnos.setdefault(k, []).append(v_log.unsqueeze(1))


        # ---- ----- ----
        # Final post-processing
        # ---- ----- ----
        all_fluxes  = {k: torch.cat(v, dim=1) for k, v in all_fluxes.items()}
        all_states  = {k: torch.cat(v, dim=1) for k, v in all_states.items()}
        all_diagnos = {k: torch.cat(v, dim=1) for k, v in all_diagnos.items()}
        all_params  = {k: torch.cat(v, dim=1) for k, v in all_params.items()}

        return {
            'fluxes':  all_fluxes,
            'states':  all_states,
            'diagnos': all_diagnos,
            'params':  all_params,
            'hidden':  hidden,
        }


    
