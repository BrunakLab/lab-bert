import os
from enum import Enum, StrEnum
from typing import TYPE_CHECKING, List, Literal, NotRequired, Optional, TypedDict, Union

if TYPE_CHECKING:
    from torch import Tensor

PathLike = Union[str, os.PathLike[str]]

CodeEmbedStrategy = Literal["embed", "none"]
ValueEmbedStrategy = Literal["continuous", "flag", "none"]


class MLMOutput(TypedDict):
    mlm: "Tensor"
    encoding: "Tensor"
    val: "Tensor"


class TrajectoryInput(TypedDict):
    code: "Tensor"
    age_years: "Tensor"
    time_to_end: "Tensor"
    lab_values: "Tensor"


class TrajectoryBatch(TrajectoryInput):
    pid: int | List[int]
    labels: "Tensor"
    attention_mask: NotRequired["Tensor"]


class EmbeddingBatch(TypedDict):
    pid: int | List[int]
    labels: "Tensor"
    embedding: "Tensor"
    code: "Tensor"
    attention_mask: "Tensor"
    genetics: NotRequired["Tensor"]


class PretrainBatch(TrajectoryBatch):
    lab_value_labels: "Tensor"


class PreTrainStepOutput(TypedDict):
    mlm_loss: "Tensor"
    lab_value_loss: "Tensor"
    targets: "Tensor"
    preds: "Tensor"


class PretrainEventCols(Enum):
    pid = 0
    age = 1
    code = 2


class TruncationMode(Enum):
    random = 0
    start = 1
    end = 2


class PretrainTrajectoryCols(Enum):
    pid = 0
    start_idx = 1
    min_end_idx = 2
    max_end_idx = 3
    patient_end_idx = 4


class Modality(StrEnum):
    DIAGNOSIS = "diagnosis"
    PRESCRIPTION = "prescription"
    LAB = "lab"


class Event(TypedDict):
    token: str
    token_index: int
    chapter: Optional[str]
    modality: Optional[str]
    code: str
    flag: NotRequired[int]


class TokenizerType(Enum):
    HIERACHAL = 0
    LAB = 1


class SplitGroup(StrEnum):
    TRAIN = "train"
    VALIDATION = "validation"
    TEST = "test"


class CprCols(StrEnum):
    person_id = "person_id"
    person_hash = "person_hash"
    status_date = "status_date"
    status = "status"
    birthdate = "birthdate"
    sex = "sex"
    end_of_data_date = "end_of_data_date"


class LprCols(StrEnum):
    contact = "contact"
    diag_code = "diag_code"
    diag_type = "diag_type"
    person_id = CprCols.person_id
    contact_start_date = "contact_start_date"
    contact_end_date = "contact_end_date"


class LabCols(StrEnum):
    person_id = CprCols.person_id
    date = "date"
    analysis_code = "analysis_code"
    labid = "lab_id"
    ref_upper = "ref_upper"
    ref_lower = "ref_lower"
    val = "value"
    unit = "unit"
    component = "component"
    system = "system"
    result_type = "result_type"


class LsrCols(StrEnum):
    person_id = CprCols.person_id
    date = "date"
    item_code = "item_code"
    atc_code = "atc_code"


class DiaCols(StrEnum):
    person_id = CprCols.person_id
    sex = CprCols.sex
    birthdate = CprCols.birthdate
    diabetes_age_days = "diabetes_age_days"
    diabetes_date = "diabetes_date"
    diabetes_diagnosis_reason = "diabetes_diagnosis_reason"
    diabetes_type_steno = "diabetes_type_steno"
    diabetes_type_steno_reason = "diabetes_type_steno_reason"
    diabetes_type_steno_ins36m = "diabetes_type_steno_ins36m"
    diabetes_type_steno_ins36m_reason = "diabetes_type_steno_ins36m_reason"
    diabetes_type_icd = "diabetes_type_icd"
    diabetes_type_icd_reason = "diabetes_type_icd_reason"
    diabetes_type_icd_ins36m = "diabetes_type_icd_ins36m"
    diabetes_type_icd_ins36m_reason = "diabetes_type_icd_ins36m_reason"
    diabetes_type_icd_v2 = "diabetes_type_icd_v2"
    diabetes_type_icd_v2_reason = "diabetes_type_icd_v2_reason"
    diabetes_type_icd_v2_ins36m = "diabetes_type_icd_v2_ins36m"
    diabetes_type_icd_v2_ins36m_reason = "diabetes_type_icd_v2_ins36m_reason"
    diabetes_type_cpeptide = "diabetes_type_cpeptide"
    diabetes_type_cpeptide_reason = "diabetes_type_cpeptide_reason"
    diag_insulin_first = "diag_insulin_first"
    diag_insulin_count = "diag_insulin_count"
    diag_non_insulin_first = "diag_non_insulin_first"
    diag_non_insulin_count = "diag_non_insulin_count"
    diag_other_first = "diag_other_first"
    diag_other_count = "diag_other_count"
    diag_pcos_first = "diag_pcos_first"
    diag_pcos_count = "diag_pcos_count"
    diag_gdm_first = "diag_gdm_first"
    diag_gdm_count = "diag_gdm_count"
    diag_insulin_last = "diag_insulin_last"
    diag_non_insulin_last = "diag_non_insulin_last"
    diag_other_last = "diag_other_last"
    diag_pcos_last = "diag_pcos_last"
    diag_gdm_last = "diag_gdm_last"
    diag_cystic_fibrosis_count = "diag_cystic_fibrosis_count"
    diag_cystic_fibrosis_first = "diag_cystic_fibrosis_first"
    diag_cystic_fibrosis_last = "diag_cystic_fibrosis_last"
    prescription_insulin_first = "prescription_insulin_first"
    prescription_insulin_last = "prescription_insulin_last"
    prescription_insulin_count = "prescription_insulin_count"
    prescription_glucagon_first = "prescription_glucagon_first"
    prescription_glucagon_last = "prescription_glucagon_last"
    prescription_glucagon_count = "prescription_glucagon_count"
    prescription_other_antidiabetica_first = "prescription_other_antidiabetica_first"
    prescription_other_antidiabetica_last = "prescription_other_antidiabetica_last"
    prescription_other_antidiabetica_count = "prescription_other_antidiabetica_count"
    prescription_metformin_first = "prescription_metformin_first"
    prescription_metformin_last = "prescription_metformin_last"
    prescription_metformin_count = "prescription_metformin_count"
    cpeptide_all_count = "cpeptide_all_count"
    cpeptide_all_first = "cpeptide_all_first"
    cpeptide_all_last = "cpeptide_all_last"
    cpeptide_low_count = "cpeptide_low_count"
    cpeptide_low_first = "cpeptide_low_first"
    cpeptide_low_last = "cpeptide_low_last"
    cpeptide_mid_count = "cpeptide_mid_count"
    cpeptide_mid_first = "cpeptide_mid_first"
    cpeptide_mid_last = "cpeptide_mid_last"
    autoantibody_all_count = "autoantibody_all_count"
    autoantibody_all_first = "autoantibody_all_first"
    autoantibody_all_last = "autoantibody_all_last"
    autoantibody_high_count = "autoantibody_high_count"
    autoantibody_high_first = "autoantibody_high_first"
    autoantibody_high_last = "autoantibody_high_last"


class DataInputCols(StrEnum):
    person_id = CprCols.person_id
    code = "code"
    days_from_birth = "days_from_birth"
    val = LabCols.val


class MetadataCols(StrEnum):
    person_id = CprCols.person_id
    split_group = "split_group"


class FinetuneMetadataCols(StrEnum):
    person_id = CprCols.person_id
    split_group = MetadataCols.split_group
    label = "label"
    diagnosis_age_days = "diagnosis_age_days"
    diagnosis_date = "diagnosis_date"


class OralCohortCols(StrEnum):
    person_id = CprCols.person_id
    oral_person_id = "oral_person_id"
