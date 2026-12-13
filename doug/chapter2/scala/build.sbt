// Name of the package
name := "main/scala/chapter2"
// Version of our package
version := "1.0"
// Version of Scala: what the book uses, and what Spark 3.0.x is built for.
// Needs Java 8 or 11 (see .java-version at the repo root).
scalaVersion := "2.12.10"
// Spark library dependencies
// The book uses 3.0.0-preview2; 3.0.3 is the last 3.0.x patch release, and
// matches the spark-submit from doug/requirements.txt.
// "provided" because spark-submit supplies Spark at runtime.
libraryDependencies ++= Seq(
  "org.apache.spark" %% "spark-core" % "3.0.3" % "provided",
  "org.apache.spark" %% "spark-sql" % "3.0.3" % "provided"
)
