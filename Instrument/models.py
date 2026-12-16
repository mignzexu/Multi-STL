from utils.cfg_up import config_update



class Model_Instrument:
    def __init__(self, configs, mode):
        self.configs = configs
        self.mode = mode
        self.model_name = self.configs.load_model.lower()
        self.model = None
        self.loss_function = None
        self.load_model()

    def load_model(self):
        if self.model_name == 'gsta':
            from models.SimVP_gSTA import Model, gSTA_Config

            if self.mode == 'train' :
                model_config = gSTA_Config(getattr(self.configs, "model_config", None)).model_config
                self.configs = config_update(self.configs, model_config)

            self.model = Model

        elif self.model_name == 'msradar':
            from models.MSRadar import Model, MS_RadarFormer_Config

            if self.mode == 'train' :
                model_config = MS_RadarFormer_Config(getattr(self.configs, "model_config", None)).model_config
                self.configs = config_update(self.configs, model_config)

            self.model = Model

        elif self.model_name == "stpanet":
            from models.STPANet import Model, STPANet_Config

            if self.mode == 'train' :
                model_config = STPANet_Config(getattr(self.configs, "model_config", None)).model_config
                self.configs = config_update(self.configs, model_config)

            self.model = Model

        elif self.model_name == "gvbf":
            from models.GVBF import Model, GVBF_Config

            if self.mode == 'train' :
                config_name = self.configs.model_config
                model_config = GVBF_Config(config_name).model_config
                self.configs = config_update(self.configs, model_config)

            self.model = Model

        elif self.model_name == "sbflow":
            from models.SBFlow.config import SBFlow_Config

            if self.mode == 'train' :
                config_name = self.configs.model_config
                model_config = SBFlow_Config(config_name).model_config
                self.configs = config_update(self.configs, model_config)

            from models.SBFlow.Model import Model

            self.model = Model

        elif self.model_name == "drift":
            from models.Drift import Model, Drift_Config

            if self.mode == 'train' :
                config_name = self.configs.model_config
                model_config = Drift_Config(config_name).model_config
                self.configs = config_update(self.configs, model_config)

            self.model = Model

        elif self.model_name == "convlstm":
            from models.ConvLSTM import Model, ConvLSTM_Config

            if self.mode == 'train' :
                model_config = ConvLSTM_Config(getattr(self.configs, "model_config", None)).model_config
                self.configs = config_update(self.configs, model_config)

            self.model = Model

        elif self.model_name == "e3dlstm":
            from models.E3DLSTM import Model, E3DLSTM_Config

            if self.mode == 'train' :
                model_config = E3DLSTM_Config(getattr(self.configs, "model_config", None)).model_config
                self.configs = config_update(self.configs, model_config)

            self.model = Model

        elif self.model_name == "mau":
            from models.MAU import Model, MAU_Config

            if self.mode == 'train' :
                model_config = MAU_Config(getattr(self.configs, "model_config", None)).model_config
                self.configs = config_update(self.configs, model_config)

            self.model = Model

        elif self.model_name == "mim":
            from models.MIM import Model, MIM_Config

            if self.mode == 'train' :
                model_config = MIM_Config(getattr(self.configs, "model_config", None)).model_config
                self.configs = config_update(self.configs, model_config)

            self.model = Model

        elif self.model_name == "mmvp":
            from models.MMVP import Model, MMVP_Config

            if self.mode == 'train' :
                model_config = MMVP_Config(getattr(self.configs, "model_config", None)).model_config
                self.configs = config_update(self.configs, model_config)

            self.model = Model

        elif self.model_name == "predrnnpp":
            from models.PerdRNNpp import Model, PredRNNpp_Config

            if self.mode == 'train' :
                model_config = PredRNNpp_Config(getattr(self.configs, "model_config", None)).model_config
                self.configs = config_update(self.configs, model_config)

            self.model = Model

        elif self.model_name == "phydnet":
            from models.PhyDNet import Model, PhyDNet_Config

            if self.mode == 'train' :
                model_config = PhyDNet_Config(getattr(self.configs, "model_config", None)).model_config
                self.configs = config_update(self.configs, model_config)

            self.model = Model

        elif self.model_name == "poolformer":
            from models.PoolFormer import Model, Poolformer_Config

            if self.mode == 'train' :
                model_config = Poolformer_Config(getattr(self.configs, "model_config", None)).model_config
                self.configs = config_update(self.configs, model_config)

            self.model = Model

        elif self.model_name == "cef":
            from models.CEF import Model, CEF_Config

            if self.mode == "train":
                model_config = CEF_Config(getattr(self.configs, "model_config", None)).model_config
                self.configs = config_update(self.configs, model_config)

            self.model = Model

        elif self.model_name == "diffcast":
            from models.DiffCast import Model, DiffCast_Config

            if self.mode == "train":
                model_config = DiffCast_Config(getattr(self.configs, "model_config", None)).model_config
                self.configs = config_update(self.configs, model_config)

            self.model = Model

        elif self.model_name == "cascast":
            from models.CasCast import CasCast_Config, resolve_model

            if self.mode == "train":
                model_config = CasCast_Config(getattr(self.configs, "model_config", None), self.configs.train_stage).model_config
                self.configs = config_update(self.configs, model_config)

            self.model = resolve_model(self.configs)

        elif self.model_name == "duocast":
            from models.DuoCast import DuoCast_Config, resolve_model

            if self.mode == "train":
                model_config = DuoCast_Config(getattr(self.configs, "model_config", None), self.configs.train_stage).model_config
                self.configs = config_update(self.configs, model_config)

            self.model = resolve_model(self.configs)

        elif self.model_name in {"ssldm_isi", "sisldm_isi"}:
            from models.SSLDM_ISI import SSLDM_ISI_Config, resolve_model

            if self.mode == "train":
                model_config = SSLDM_ISI_Config(getattr(self.configs, "model_config", None), self.configs.train_stage).model_config
                self.configs = config_update(self.configs, model_config)

            self.model = resolve_model(self.configs)

        elif self.model_name in {"weather_rf", "weather-rf"}:
            from models.WeatherRF import WeatherRF_Config, resolve_model

            if self.mode == "train":
                model_config = WeatherRF_Config(getattr(self.configs, "model_config", None), self.configs.train_stage).model_config
                self.configs = config_update(self.configs, model_config)

            self.model = resolve_model(self.configs)

        elif self.model_name == "archesweathergen":
            from models.ArchesWeatherGen import Arches_Config, resolve_model

            if self.mode == "train":
                model_config = Arches_Config(getattr(self.configs, "model_config", None), self.configs.train_stage).model_config
                self.configs = config_update(self.configs, model_config)

            self.model = resolve_model(self.configs)

        elif self.model_name == "ladcast":
            from models.LaDCast import LaDCast_Config, resolve_model

            if self.mode == "train":
                model_config = LaDCast_Config(getattr(self.configs, "model_config", None), self.configs.train_stage).model_config
                self.configs = config_update(self.configs, model_config)

            self.model = resolve_model(self.configs)

        elif self.model_name == "wind":
            from models.WIND import Model, WIND_Config

            if self.mode == "train":
                model_config = WIND_Config(getattr(self.configs, "model_config", None)).model_config
                self.configs = config_update(self.configs, model_config)

            self.model = Model

        elif self.model_name == "diffwind":
            from models.DiffWind import Model, DiffWind_Config

            if self.mode == "train":
                model_config = DiffWind_Config(getattr(self.configs, "model_config", None)).model_config
                self.configs = config_update(self.configs, model_config)

            self.model = Model

        elif self.model_name == "tianxing_s2s":
            from models.TianXingS2S import TianXing_Config, resolve_model

            if self.mode == "train":
                model_config = TianXing_Config(getattr(self.configs, "model_config", None), self.configs.train_stage).model_config
                self.configs = config_update(self.configs, model_config)

            self.model = resolve_model(self.configs)

        elif self.model_name == "prediff":
            from models.PreDiff import Model, PreDiff_Config

            if self.mode == "train":
                model_config = PreDiff_Config(getattr(self.configs, "model_config", None)).model_config
                self.configs = config_update(self.configs, model_config)

            self.model = Model

        elif self.model_name == "predrnn":
            from models.PredRNN import Model, PredRNN_Config

            if self.mode == 'train' :
                model_config = PredRNN_Config(getattr(self.configs, "model_config", None)).model_config
                self.configs = config_update(self.configs, model_config)

            self.model = Model

        elif self.model_name == "predrnnv2":
            from models.PredRNNv2 import Model, PredRNNv2_Config

            if self.mode == 'train' :
                model_config = PredRNNv2_Config(getattr(self.configs, "model_config", None)).model_config
                self.configs = config_update(self.configs, model_config)

            self.model = Model

        elif self.model_name == "simvp_incepu":
            from models.SimVP_IncepU import Model, IncepU_Config

            if self.mode == 'train' :
                model_config = IncepU_Config(getattr(self.configs, "model_config", None)).model_config
                self.configs = config_update(self.configs, model_config)

            self.model = Model

        elif self.model_name == "swinlstm" or self.model_name == "swinlstm_d":
            from models.SwinLSTM import Model, SwinLSTM_Config

            if self.mode == 'train' :
                model_config = SwinLSTM_Config(getattr(self.configs, "model_config", None)).model_config
                self.configs = config_update(self.configs, model_config)

            self.model = Model

        elif self.model_name == "swinlstm_b":
            from models.SwinLSTM_B import Model, SwinLSTM_B_Config

            if self.mode == 'train' :
                model_config = SwinLSTM_B_Config(getattr(self.configs, "model_config", None)).model_config
                self.configs = config_update(self.configs, model_config)

            self.model = Model

        elif self.model_name == "tau":
            from models.TAU import Model, TAU_Config

            if self.mode == 'train' :
                model_config = TAU_Config(getattr(self.configs, "model_config", None)).model_config
                self.configs = config_update(self.configs, model_config)

            self.model = Model

        elif self.model_name == "test2":
            from models.test2.Config import Test2_Config
            from models.test2.Model import resolve_model

            if self.mode == 'train' :
                config_name = self.configs.model_config
                model_config = Test2_Config(config_name, self.configs.train_stage).model_config
                self.configs = config_update(self.configs, model_config)

            self.model = resolve_model(self.configs)

        elif self.model_name == "flowcast":
            from models.FlowCast import FlowCast_Config, resolve_model

            if self.mode == "train":
                config_name = getattr(self.configs, "model_config", None)
                model_config = FlowCast_Config(config_name, self.configs.train_stage).model_config
                self.configs = config_update(self.configs, model_config)

            self.model = resolve_model(self.configs)

        else:
            raise NotImplementedError(f'{self.model_name} model not implemented')
