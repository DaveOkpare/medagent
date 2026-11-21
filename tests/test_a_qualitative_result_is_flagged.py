"""Flagging a result whose answer is a word rather than a figure."""

from sampling.let_each_result_be_flagged_by_its_own_range import the_answer_found_something


def test_a_positive_answer_against_a_negative_reference_is_abnormal() -> None:
    assert the_answer_found_something("Positive", "Negative") is True
    assert the_answer_found_something("Reactive", "Non-reactive") is True
    assert the_answer_found_something("Detected", "Not detected") is True


def test_an_answer_agreeing_with_its_reference_is_normal() -> None:
    assert the_answer_found_something("Negative", "Negative") is False
    assert the_answer_found_something("Not Detected", "Negative") is False
    assert the_answer_found_something("No growth", "No growth") is False
    assert the_answer_found_something("None seen", "Negative") is False


def test_an_answer_that_is_neither_is_left_to_the_record() -> None:
    for said in ("Pending", "Result pending", "Not performed", "Trace", "Few", "-", "Normal"):
        assert the_answer_found_something(said, "Negative") is None


def test_a_figure_is_left_to_the_range() -> None:
    assert the_answer_found_something("12.4 g/dL", "Negative") is None


def test_a_reference_that_is_a_span_is_left_to_the_range() -> None:
    assert the_answer_found_something("Positive", "11.5-16.5 g/dL") is None


def test_spacing_and_case_do_not_matter() -> None:
    assert the_answer_found_something(" positive ", "  NEGATIVE ") is True
    assert the_answer_found_something("non reactive", "Non-Reactive") is False


def test_an_organism_named_on_a_sterile_culture_is_abnormal() -> None:
    assert the_answer_found_something("Escherichia coli", "No growth") is True
    assert the_answer_found_something("P. falciparum", "None seen") is True
    assert the_answer_found_something("Gram-negative bacilli", "No significant growth") is True


def test_an_organism_named_only_to_rule_it_out_is_normal() -> None:
    assert the_answer_found_something("negative for Mycobacterium tuberculosis",
                                      "Not detected") is False
    assert the_answer_found_something("No Entamoeba organisms detected", "No growth") is False


def test_a_whole_report_of_denials_found_nothing() -> None:
    assert the_answer_found_something("No pathogenic bacteria isolated", "No growth") is False


def test_a_denial_that_affirms_something_later_is_left_to_the_record() -> None:
    assert the_answer_found_something("No bacterial growth; viral PCR positive for mumps",
                                      "No growth") is None


def test_a_reference_that_names_the_abnormal_result_is_not_read() -> None:
    """A range saying "Positive" is the fault, and `AS_THE_RANGE_SHOULD_READ` corrects it."""
    assert the_answer_found_something("Negative", "Positive") is None


def test_a_positive_answer_with_its_measurement_in_brackets_is_abnormal() -> None:
    assert the_answer_found_something("Positive (45 IU/mL)", "Negative") is True
    assert the_answer_found_something("Positive (3+)", "Negative") is True


def test_a_bracketed_figure_after_a_negative_answer_is_left_alone() -> None:
    assert the_answer_found_something("Negative (0 IU/mL)", "Negative") is None
