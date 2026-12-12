package com.jmjava.slm.inference;

/** Pins recorded in every benchmark report. */
public final class Versions {
    public static final String NAME = "slm-fornax";
    public static final String VERSION = "0.1.0-SNAPSHOT";
    /** Maven coordinate org.fornax4j:fornax-llama. Inspected sources, not a guessed API. */
    public static final String FORNAX = "0.3.15";
    public static final String FORNAX_GROUP = "org.fornax4j";
    /** Previous runner. It still imports org.liberationdata.kiln at this commit. */
    public static final String PREVIOUS_RUNNER_REPO = "jmjava/slm-kiln";
    public static final String PREVIOUS_RUNNER_COMMIT = "a1042217eb206aff465f55db0419409d8184d114";
    /** PyPI distribution of Graphify-Labs/graphify at GRAPHIFY_COMMIT. Import name is graphify. */
    public static final String GRAPHIFY_PYTHON = "graphifyy==0.9.129";
    public static final String GRAPHIFY_COMMIT = "464e551a0dea57f821965c5b2085ab0aa99dfc53";

    private Versions() {
    }
}
