
package org.cec.moo;

import java.io.*;
import java.nio.charset.StandardCharsets;
import java.nio.file.*;
import java.util.*;
import java.util.stream.Collectors;
import org.cec.moo.OptimizerBridge.Mapping;

public class ScenarioNSGA3 {

    static class Node {
        int id; double x,y; int cpu, mem, bw; int idle;
    }
    static class Link { int a,b,bandwidth; }
    static class Service {
        int id; double ux,uy; int cpu,mem,bw; double maxLat; int stateMb; int currentNode;
    }

    public static void main(String[] args) throws Exception {
        System.out.println("=== iFogSIM2 × NSGA-III (pymoo) Realistic Scenario ===");

        Properties p = loadProps("scenario.properties");
        long seed = Long.parseLong(p.getProperty("seed", "42"));
        Random rnd = new Random(seed);

        int clusters = Integer.parseInt(p.getProperty("clusters","3"));
        int npc = Integer.parseInt(p.getProperty("nodes.per.cluster","4"));
        int users = Integer.parseInt(p.getProperty("users","60"));

        // 1) Build a grid topology clusters * npc (e.g., 3x4 -> 12 nodes)
        List<Node> nodes = new ArrayList<>();
        int id = 0;
        int cols = 4, rows = 3;
        for (int r=0; r<rows; r++) {
            for (int c=0; c<cols; c++) {
                Node n = new Node();
                n.id = id++;
                n.x = c*2; n.y = r*2;
                int[] cpus = {8,16,32};
                n.cpu = cpus[rnd.nextInt(cpus.length)];
                n.mem = n.cpu*2;
                int[] bws = {200,500,1000};
                n.bw = bws[rnd.nextInt(bws.length)];
                n.idle = 20 + n.cpu;
                nodes.add(n);
            }
        }
        // 2) Links (mesh grid)
        List<Link> links = new ArrayList<>();
        for (Node n : nodes) {
            for (Node m : nodes) {
                if (m.id == n.id) continue;
                // 4-neighborhood
                if ((m.x == n.x && Math.abs(m.y-n.y)==2) || (m.y == n.y && Math.abs(m.x-n.x)==2)) {
                    Link L = new Link();
                    L.a = n.id; L.b = m.id; L.bandwidth = (n.y==m.y?800:600);
                    // avoid duplicates by a<b
                    if (L.a < L.b) links.add(L);
                }
            }
        }

        // 3) Services (AR, Video, Control)
        List<Service> svcs = new ArrayList<>();
        for (int i=0; i<users; i++) {
            Service s = new Service();
            s.id = i;
            s.ux = round(rnd.nextDouble()*6, 2);
            s.uy = round(rnd.nextDouble()*4, 2);
            int t = rnd.nextInt(3);
            if (t==0) { // AR
                s.cpu=2; s.mem=2; s.bw=10; s.maxLat=25.0; s.stateMb=150;
            } else if (t==1) { // Video
                s.cpu=4; s.mem=4; s.bw=30; s.maxLat=60.0; s.stateMb=400;
            } else { // Control
                s.cpu=1; s.mem=1; s.bw=5; s.maxLat=20.0; s.stateMb=80;
            }
            s.currentNode = rnd.nextInt(nodes.size());
            svcs.add(s);
        }

        // 4) Export state.json
        exportStateJSON(nodes, links, svcs);

        // 5) Run optimizer
        OptimizerBridge bridge = new OptimizerBridge();
        bridge.runOptimizer();

        // 6) Read mapping and (TODO) apply to your real iFogSIM2 modules
        Mapping mapping = bridge.readMapping();
        System.out.println("TODO: applyMapping(mapping) & applyMigrations(mapping) with your iFogSIM2 APIs");

        System.out.println("=== Scenario complete ===");
    }

    static Properties loadProps(String name) throws IOException {
        Properties p = new Properties();
        try (InputStream in = ScenarioNSGA3.class.getResourceAsStream("/" + name)) {
            if (in != null) p.load(in);
        }
        // also check src root copy (for Eclipse runs)
        Path p2 = Paths.get("src", "org", "example", "ifog", name);
        if (Files.exists(p2)) try (InputStream in = Files.newInputStream(p2)) { p.load(in); }
        return p;
    }

    static void exportStateJSON(List<Node> nodes, List<Link> links, List<Service> svcs) throws IOException {
        StringBuilder sb = new StringBuilder();
        sb.append("{\n");
        sb.append("  \"alpha_energy\": 0.001,\n");
        sb.append("  \"delta_downtime\": 1.0,\n");
        sb.append("  \"t_down_ms\": 10.0,\n");
        sb.append("  \"net_speed_km_per_ms\": 0.2,\n");
        // nodes
        sb.append("  \"nodes\": [\n");
        for (int i=0;i<nodes.size();i++) {
            Node n = nodes.get(i);
            sb.append(String.format(Locale.US,
                "    {\"id\": %d, \"x\": %.2f, \"y\": %.2f, \"cap\": {\"cpu\": %d, \"mem\": %d, \"bw\": %d}, \"power\": {\"idle\": %d}}%s\n",
                n.id, n.x, n.y, n.cpu, n.mem, n.bw, n.idle, (i<nodes.size()-1?",":"")));
        }
        sb.append("  ],\n");
        // links
        sb.append("  \"links\": [\n");
        for (int i=0;i<links.size();i++) {
            Link L = links.get(i);
            sb.append(String.format(Locale.US,
                "    {\"a\": %d, \"b\": %d, \"bandwidth_mbps\": %d}%s\n",
                L.a, L.b, L.bandwidth, (i<links.size()-1?",":"")));
        }
        sb.append("  ],\n");
        // services
        sb.append("  \"services\": [\n");
        for (int i=0;i<svcs.size();i++) {
            Service s = svcs.get(i);
            sb.append(String.format(Locale.US,
                "    {\"id\": %d, \"user\": {\"x\": %.2f, \"y\": %.2f}, \"req\": {\"cpu\": %d, \"mem\": %d, \"bw\": %d}, \"qos\": {\"max_latency\": %.2f}, \"migration\": {\"state_mb\": %d}, \"current_node\": %d}%s\n",
                s.id, s.ux, s.uy, s.cpu, s.mem, s.bw, s.maxLat, s.stateMb, s.currentNode, (i<svcs.size()-1?",":"")));
        }
        sb.append("  ]\n");
        sb.append("}\n");
        Path stateOut = Paths.get("python", "state.json");
        Files.createDirectories(stateOut.getParent());
        Files.write(stateOut, sb.toString().getBytes(StandardCharsets.UTF_8));
        System.out.println("State exported to " + stateOut.toAbsolutePath());
    }

    static double round(double v, int p) {
        double m = Math.pow(10, p);
        return Math.round(v*m)/m;
    }
}
