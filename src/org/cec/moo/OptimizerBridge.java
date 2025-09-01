
package org.cec.moo;

import java.io.*;
import java.nio.charset.StandardCharsets;
import java.nio.file.*;
import java.util.Properties;

public class OptimizerBridge {

    private final String pythonExec;
    private final String workingDir;
    private final String script;
    private final String statePath;
    private final String mappingPath;
    private final String gens;
    private final String pop;

    public OptimizerBridge() {
        Properties p = loadProperties();
        this.pythonExec = p.getProperty("python.exec", "python");
        this.workingDir = p.getProperty("python.working.dir", "python");
        this.script = p.getProperty("optimizer.script", "optimizer.py");
        this.statePath = p.getProperty("state.path", "python/state.json");
        this.mappingPath = p.getProperty("mapping.path", "python/mapping.json");
        this.gens = p.getProperty("gens", "200");
        this.pop = p.getProperty("pop", "120");
    }

    private Properties loadProperties() {
        Properties p = new Properties();
        String[] candidates = new String[]{
                "config.properties",                          // classpath root
                "/config.properties",                         // absolute classpath
                "org/cec/moo/config.properties"          // packaged with code
        };
        // 1) Try classpath resources
        for (String name : candidates) {
            try (InputStream in = OptimizerBridge.class.getClassLoader().getResourceAsStream(name.replaceFirst("^/", ""))) {
                if (in != null) {
                    p.load(in);
                    System.out.println("[CFG] Loaded from CLASSPATH: " + name);
                    return p;
                }
            } catch (IOException ignored) { }
        }
        // 2) Try filesystem fallbacks (common run locations)
        String[] files = new String[]{
                "config.properties",
                "resources/config.properties",
                "src/config.properties",
                "src/org/example/ifog/config.properties"
        };
        for (String path : files) {
            Path fp = Paths.get(path);
            if (Files.exists(fp)) {
                try (InputStream in = Files.newInputStream(fp)) {
                    p.load(in);
                    System.out.println("[CFG] Loaded from FILE: " + fp.toAbsolutePath());
                    return p;
                } catch (IOException ignored) { }
            }
        }
        throw new RuntimeException("config.properties not found on classpath or filesystem. " +
                "Place it in resources/ (added as Source Folder) or alongside src/ and refresh the project.");
    }

    public void runOptimizer() throws IOException, InterruptedException {
        ProcessBuilder pb = new ProcessBuilder(
                pythonExec, script,
                "--state", statePath,
                "--out", mappingPath,
                "--gens", gens,
                "--pop", pop
        );
        pb.directory(new File(workingDir));
        pb.redirectErrorStream(true);
        Process p = pb.start();
        try (BufferedReader br = new BufferedReader(new InputStreamReader(p.getInputStream(), StandardCharsets.UTF_8))) {
            String line;
            while ((line = br.readLine()) != null) {
                System.out.println("[OPT] " + line);
            }
        }
        int rc = p.waitFor();
        if (rc != 0) throw new RuntimeException("Optimizer failed with code " + rc);
        System.out.println("Optimizer mapping available at: " + mappingPath);
    }

    public Mapping readMapping() throws IOException {
        String json = new String(Files.readAllBytes(Paths.get(workingDir, mappingPath)), StandardCharsets.UTF_8);
        return Mapping.fromJson(json);
    }

    // --- Minimal mapping object ---
    public static class Mapping {
        public static class Placement {
            public int service_id;
            public int node;
        }
        public static class Migration {
            public int service_id;
            public int target_node;
        }
        public Placement[] placements;
        public Migration[] migrations;

        public static Mapping fromJson(String json) throws IOException {
            System.out.println("Mapping JSON:\n" + json);
            return new Mapping();
        }
    }
}
